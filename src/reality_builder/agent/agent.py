"""Define the two agents: the worker, which rebuilds tiles in Blender, and the manager, which directs the workers.

A worker acts only inside its wgit workspace, except that it can read the asset cache and add
to it with `wtools asset-download`. The manager turns the owner's goals into tile
assignments, reviews the workers' pull requests and accepts them one at a time. It acts on
the world directory, runs the world commands of wgit, and has a checkout of its own,
manager/checkout/, where it applies a pull request's diff and renders it.

An agent is a tool executor plus a session. The executor (ToolExecutor for a worker,
ManagerToolExecutor for the manager) holds what differs between the two: the system prompt,
the tools and what they may touch. The session (AgentSession) is one conversation on the
backend that the agent config names: a loop on the Claude API or the OpenAI API
(backend_anthropic.py, backend_openai.py), or one of the programs Claude Code and Codex, which
bring their own tools. An allowlist holds Claude Code to the same limits. Codex runs its commands
in a sandbox, and only the commands of its rules file may leave it.

run_worker and run_manager run one agent in the current process; scripts/run_workflow.py calls
them. A worker's run is one task. The manager's run (Manager) goes on as long as there is
something to act on: it reads the world's event log, answers what is new, starts workers with
`wgit start-worker`, and waits for them.
"""

import base64
import ctypes
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path

from omegaconf import OmegaConf
from PIL import Image

from reality_builder.agent.agent_utils import (
    agent_environment, agent_run, claude_code_transcript, codex_transcript, codex_usage_cost, describe_codex_item, describe_event,
    describe_tool, latest_codex_transcript, manager_dir, read_session, record_chat, running_workers, send_message, total_input_tokens,
)
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.cli.world_git_utils import write_json
from reality_builder.render.render import render_config

WORKER_PROMPT = (Path(__file__).parent / "system_prompt.md").read_text()
MANAGER_PROMPT = (Path(__file__).parent / "system_prompt_manager.md").read_text()
WORKER_COMMANDS = ("status", "sync", "pull", "commit", "push", "rebase", "log", "usage")
WORLD_COMMANDS = ("pull-requests", "review", "accept", "close", "workers", "activity", "geocode", "start-worker", "stop-worker")
DEFAULT_TASK = (
    "Reconstruct the editable tiles of this workspace as faithfully as the evidence allows. "
    "Commit and push when the route check passes."
)
# A background Claude Code worker has no one to ask for permission, so it may use only these tools: wtools and wgit, reading
# files, editing the scene.py files of its tiles (wgit makes read-only tiles unwritable) and its notes, and the web.
WORKER_CLAUDE_CODE_TOOLS = ("Bash(wtools *)", "Bash(wgit *)", "Read", "Glob", "Grep", "Edit(tiles/*/scene.py)", "Edit(.wgit/notes/**)",
                            "WebFetch", "WebSearch")
# Minutes to wait after each failed answer in a row before the manager tries again; together they outlast a usage limit.
RETRY_MINUTES = (1, 5, 30, 60, 60, 60, 60, 60)
LIBC = ctypes.CDLL(None)


def tool(name: str, description: str, **fields: str) -> dict:
    """Tool definition in Claude API form (OpenAIBackend converts it); fields gives each required input a type, "text" or "arguments"."""
    types = {"text": {"type": "string"}, "arguments": {"type": "array", "items": {"type": "string"}}}
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": {k: types[v] for k, v in fields.items()}, "required": list(fields)}}


WORKER_TOOLS = [
    tool("wtools", "Run `wtools <args>` in the workspace: overview, roads, features, height, locate, view, render, top-down, "
                   "aerial, compare-aerial, photos, align, contact-sheet, assets, asset-download. "
                   "Output is JSON; use view_image to look at images it writes.", args="arguments"),
    tool("wgit", f"Run `wgit <args>` in the workspace: {', '.join(WORKER_COMMANDS)}.", args="arguments"),
    tool("read_file", "Read a text file in the workspace, in the reality_builder source tree (path starting with src/), "
                      "or in the asset cache (absolute path).", path="text"),
    tool("write_file", "Write a text file, given in full, in the workspace (scene.py of an editable tile, or notes under .wgit/).",
         path="text", content="text"),
    tool("view_image", "Look at an image (render, aerial, photo) in the workspace, or a texture in the asset cache (absolute path).",
         path="text"),
    tool("finish", "End the session with a summary of what was built, the evidence used and open issues.", summary="text"),
]
MANAGER_TOOLS = [
    tool("wgit", f"Run `wgit <args>` on the world, with --world_dir added: {', '.join(WORLD_COMMANDS)}; "
                 "or `wgit pull` in your checkout. Output is JSON.", args="arguments"),
    tool("wtools", "Run `wtools --workspace <checkout> <args>`. Output is JSON; use view_image to look at images it writes.",
         args="arguments"),
    tool("git", "Apply a pull request's diff to your checkout, or undo it, with the git commands of the system prompt.", args="arguments"),
    tool("read_file", "Read a text file in the world directory (relative path), in a worker's workspace (absolute path), "
                      "or in the reality_builder source tree (path starting with src/).", path="text"),
    tool("view_image", "Look at an image (your render, a worker's render or photo); paths as for read_file.", path="text"),
]


# JSON Schema type names to Python types, for validate_input.
JSON_TYPES = {"string": str, "array": list, "object": dict, "integer": int, "number": (int, float), "boolean": bool}


def validate_input(schema: dict, data) -> str | None:
    """Check required fields and top-level types; returns an error message or None.

    Streamed tool input can arrive truncated or malformed, so every call is checked
    before it runs.

    Args:
        schema: A tool's input_schema.
        data: Parsed tool input.

    Returns:
        A message for the model, or None if the input is valid.
    """
    if not isinstance(data, dict):
        return "input must be a JSON object"
    for name in schema.get("required", []):
        if name not in data:
            return f"missing required field '{name}'"
    for name, spec in schema.get("properties", {}).items():
        if name in data and not isinstance(data[name], JSON_TYPES[spec["type"]]):
            return f"field '{name}' must be of type {spec['type']}"
        if name in data and spec["type"] == "array" and not all(isinstance(x, str) for x in data[name]):
            return f"field '{name}' must be a list of strings"
    return None


@dataclass
class ToolResult:
    """Outcome of one tool call, in a provider-neutral form.

    Attributes:
        text: Text output shown to the model.
        images: Images to show the model.
        is_error: The call failed; the model sees the text as an error.
        finished: The agent called finish; the loop ends after this turn.
    """

    text: str
    images: list[tuple[str, str]] = field(default_factory=list)  # (media type, base64 data)
    is_error: bool = False
    finished: bool = False


class ToolExecutor:
    """Runs worker agent tool calls inside one workspace.

    Each tool reaches only these files and commands:

        read_file    workspace files, src/... in the reality_builder source tree, or the asset cache
        view_image   the same files as read_file
        write_file   tiles/<editable geohash>/<file> or .wgit/... only
        wgit         worker commands only (WORKER_COMMANDS; no review, accept, start-worker, ...)
        wtools       any command, run with the workspace as the working directory

    Attributes:
        workspace: Workspace root.
        world: Client for the workspace (its state lists the editable tiles).
        src: The reality_builder package directory.
        asset_cache: The render config's asset cache, readable by the agent.
        timeout: Limit for one command in seconds.
        max_image_side: Images are downscaled to at most this many pixels per side.
        bin: Directory with this environment's wgit and wtools scripts.
        tools: Tool definitions given to the model.
        system_prompt: System prompt given to the model.
        claude_code_tools: Allowlist that holds a Claude Code session to the same limits.
        codex_rules: Beginnings of the commands that a Codex session may run outside its sandbox.
        codex_sandbox: What Codex's sandbox lets every other command write: "workspace-write" or "read-only".
        readable_directories: Directories that a Claude Code or Codex session may read besides the workspace.
        on_tool: Called with (name, input, result) after every tool call, or None.
    """

    tools = WORKER_TOOLS
    system_prompt = WORKER_PROMPT
    claude_code_tools = WORKER_CLAUDE_CODE_TOOLS
    codex_rules = [["wtools"], ["wgit", list(WORKER_COMMANDS)]]
    codex_sandbox = "workspace-write"
    on_tool = None

    def __init__(self, workspace: Path, timeout: float = 1800.0, max_image_side: int = 1568):
        self.workspace = Path(workspace).resolve()
        self.world = WorldGit(self.workspace)
        self.src = Path(__file__).resolve().parents[2]
        self.asset_cache = Path(render_config().asset_cache).expanduser().resolve()
        self.timeout = timeout
        self.max_image_side = max_image_side
        self.bin = Path(sys.executable).parent
        self.readable_directories = [self.src, self.asset_cache]

    def execute(self, name: str, data: dict) -> ToolResult:
        """Validate and run one tool call, then report it to on_tool.

        Unknown tools, invalid input and file or command errors come back as error
        results rather than exceptions, so the model can correct itself.

        Args:
            name: Tool name from self.tools.
            data: Tool input.

        Returns:
            The result.
        """
        result = self._execute(name, data)
        if self.on_tool:
            self.on_tool(name, data, result)
        return result

    def _execute(self, name: str, data: dict) -> ToolResult:
        """Validate and run one tool call."""
        schema = next((t["input_schema"] for t in self.tools if t["name"] == name), None)
        if schema is None:
            return ToolResult(f"unknown tool '{name}'", is_error=True)
        error = validate_input(schema, data)
        if error:
            return ToolResult(f"invalid input: {error}", is_error=True)
        try:
            return getattr(self, f"_{name}")(**data)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)

    def _command(self, program: str, args: list[str]) -> ToolResult:
        """Run a console script of this environment; keeps the last 20000 characters of
        stdout and, on failure, the last 6000 of stderr."""
        result = subprocess.run([str(self.bin / program), *args], cwd=self.workspace, capture_output=True, text=True,
                                timeout=self.timeout)
        output = result.stdout[-20000:] + (f"\n[stderr]\n{result.stderr[-6000:]}" if result.returncode else "")
        return ToolResult(f"$ {program} {shlex.join(args)}\n{output}", is_error=result.returncode != 0)

    def _wtools(self, args: list[str]) -> ToolResult:
        """Run wtools with the given arguments."""
        return self._command("wtools", args)

    def _wgit(self, args: list[str]) -> ToolResult:
        """Run a wgit worker command; world commands are refused."""
        if not args or args[0] not in WORKER_COMMANDS:
            return ToolResult(f"agents run only these wgit commands: {', '.join(WORKER_COMMANDS)}", is_error=True)
        return self._command("wgit", args)

    def _resolve(self, path: str, writable: bool) -> Path:
        """Absolute path for a tool path, enforcing the confinement rules above.

        Args:
            path: Path relative to the workspace, "src/..." for reading source, or an absolute
                path in the asset cache for reading an asset.
            writable: Resolve for writing.

        Returns:
            The resolved path.

        Raises:
            ValueError: The path escapes its root, or is not writable by the agent.
        """
        if path.startswith("src/") and not writable:
            resolved = (self.src.parent / path).resolve()
            root = self.src
        elif Path(path).is_absolute() and Path(path).resolve().is_relative_to(self.asset_cache) and not writable:
            resolved, root = Path(path).resolve(), self.asset_cache
        else:
            resolved = (self.workspace / path).resolve()
            root = self.workspace
        if root not in resolved.parents and resolved != root:
            raise ValueError(f"{path} is outside the workspace")
        if writable:
            relative = resolved.relative_to(self.workspace)
            tile_file = relative.parts[:1] == ("tiles",) and len(relative.parts) == 3
            if not (relative.parts[:1] == (".wgit",) or (tile_file and relative.parts[1] in self.world.state["editable"])):
                raise ValueError(f"{path} is not in an editable tile or under .wgit/")
        return resolved

    def _read_file(self, path: str) -> ToolResult:
        """First 60000 characters of a text file."""
        return ToolResult(self._resolve(path, writable=False).read_text()[:60000])

    def _write_file(self, path: str, content: str) -> ToolResult:
        """Replace a file's contents, creating parent directories."""
        target = self._resolve(path, writable=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return ToolResult(f"wrote {len(content)} characters to {path}")

    def _view_image(self, path: str) -> ToolResult:
        """An image as PNG, downscaled to at most max_image_side pixels per side."""
        image = Image.open(self._resolve(path, writable=False)).convert("RGB")
        image.thumbnail((self.max_image_side, self.max_image_side))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return ToolResult(f"{path} ({image.width}x{image.height})", images=[("image/png", base64.b64encode(buffer.getvalue()).decode())])

    def _finish(self, summary: str) -> ToolResult:
        """End the session with the agent's summary."""
        return ToolResult(summary, finished=True)

    def log_turn(self, model: str, input_tokens: int, output_tokens: int, cost_usd: float, seconds: float) -> None:
        """Charge one model response to the workspace ledger (split across tiles at the next commit).

        Args:
            model: Model that produced the response (recorded as the note).
            input_tokens: All input tokens, cached or not.
            output_tokens: Output tokens, thinking included.
            cost_usd: Cost of the response.
            seconds: Wall-clock time of the response and its tool calls.
        """
        self.world.log_usage(input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=round(cost_usd, 6),
                             elapsed_seconds=round(seconds, 3), note=model)

    def log_answer(self, model: str, input_tokens: int, output_tokens: int, cost_usd: float, seconds: float) -> None:
        """Account for one Claude Code or Codex answer; a worker's session charges its own transcript instead."""


def context_prompt(world_dir: Path, workspaces_dir: Path) -> str:
    """The manager system prompt followed by the directories it works with."""
    return (f"{MANAGER_PROMPT}\nWorld directory: {world_dir}\nYour checkout: {checkout_dir(world_dir)}\n"
            f"Workspaces directory (for new workers): {workspaces_dir}\n")


def checkout_dir(world_dir: Path) -> Path:
    """Where the manager's checkout of a world goes."""
    return manager_dir(world_dir) / "checkout"


def ensure_checkout(world_dir: Path) -> Path:
    """The manager's checkout, cloned on first use; it is a workspace that is not listed as a worker."""
    checkout = checkout_dir(world_dir)
    if not (checkout / ".wgit").is_dir():
        WorldGit.clone(world_dir, checkout, "manager", register=False)
    return checkout


def checkout_commands(checkout: Path) -> list[str]:
    """The commands the manager may run in its checkout; a trailing * stands for any further arguments."""
    path = shlex.quote(str(checkout))
    return [f"wgit pull --workspace {path} --tiles *", f"wtools --workspace {path} *",
            f"git -C {path} merge --squash origin/pr/*", f"git -C {path} reset --hard"]


class ManagerToolExecutor(ToolExecutor):
    """Runs manager agent tool calls on a world directory.

    Commands run with the world directory as the working directory. read_file and view_image
    reach the world directory, every registered workspace and the source tree, read-only.

    Attributes:
        api: World API.
        checkout: The manager's checkout.
        workspaces_dir: Where new workers' workspaces go.
    """

    tools = MANAGER_TOOLS

    def __init__(self, world_dir: Path, workspaces_dir: Path, timeout: float = 3600.0, max_image_side: int = 1568):
        self.api = WorldAPI(world_dir)
        self.workspace = self.api.world_dir
        self.checkout = ensure_checkout(self.api.world_dir)
        self.workspaces_dir = Path(workspaces_dir).expanduser().resolve()
        self.src = Path(__file__).resolve().parents[2]
        self.timeout = timeout
        self.max_image_side = max_image_side
        self.bin = Path(sys.executable).parent
        self.system_prompt = context_prompt(self.api.world_dir, self.workspaces_dir)
        self.claude_code_tools = [*(f"Bash(wgit {c} *)" for c in WORLD_COMMANDS), *(f"Bash({c})" for c in checkout_commands(self.checkout)),
                                  "Read", "Glob", "Grep"]
        self.codex_rules = [["wgit", list(WORLD_COMMANDS)], *(shlex.split(c.removesuffix("*").replace("origin/pr/", ""))
                                                              for c in checkout_commands(self.checkout))]
        self.codex_sandbox = "read-only"
        self.readable_directories = [self.src, self.workspaces_dir]

    def _wgit(self, args: list[str]) -> ToolResult:
        """Run a world command with --world_dir, or `wgit pull` in the checkout; other worker commands are refused."""
        if args[:1] == ["pull"]:
            return self._checkout_command("wgit", args)
        if not args or args[0] not in WORLD_COMMANDS:
            return ToolResult(f"the manager runs only these wgit commands: {', '.join(WORLD_COMMANDS)}", is_error=True)
        extra = ["--reviewer", "manager"] if args[0] in ("review", "accept", "close") and "--reviewer" not in args else []
        return self._command("wgit", [args[0], "--world_dir", str(self.api.world_dir), *args[1:], *extra])

    def _wtools(self, args: list[str]) -> ToolResult:
        """Run wtools in the checkout."""
        return self._checkout_command("wtools", args)

    def _git(self, args: list[str]) -> ToolResult:
        """Apply a pull request's diff to the checkout, or undo it."""
        return self._checkout_command("git", args)

    def _checkout_command(self, program: str, args: list[str]) -> ToolResult:
        """Run one of checkout_commands; anything else is refused."""
        allowed = checkout_commands(self.checkout)
        if not any(fnmatchcase(shlex.join([program, *args]), pattern) for pattern in allowed):
            return ToolResult("the manager runs only these commands in its checkout:\n" + "\n".join(allowed), is_error=True)
        return self._command(shutil.which("git") if program == "git" else program, args)

    def _resolve(self, path: str, writable: bool) -> Path:
        """Absolute path for a tool path inside the world directory, a registered workspace or the source tree.

        Raises:
            ValueError: The path is outside those roots, or writing was asked for.
        """
        if writable:
            raise ValueError("the manager writes no files")
        if path.startswith("src/"):
            resolved = (self.src.parent / path).resolve()
        else:
            resolved = (self.api.world_dir / path).resolve()
        roots = [self.api.world_dir, self.src, *(Path(a["workspace"]).resolve() for a in self.api.workers())]
        if not any(resolved == root or root in resolved.parents for root in roots):
            raise ValueError(f"{path} is outside the world directory, the workspaces and the source tree")
        return resolved

    def log_turn(self, model: str, input_tokens: int, output_tokens: int, cost_usd: float, seconds: float) -> None:
        """Append one model response's tokens and cost to manager/usage.jsonl."""
        entry = {"time": time.time(), "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
                 "cost_usd": round(cost_usd, 6), "seconds": round(seconds, 3)}
        with open(manager_dir(self.api.world_dir) / "usage.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def log_answer(self, model: str, input_tokens: int, output_tokens: int, cost_usd: float, seconds: float) -> None:
        """Append one Claude Code or Codex answer's tokens and cost to manager/usage.jsonl."""
        self.log_turn(model, input_tokens, output_tokens, cost_usd, seconds)


def stop_with_parent() -> None:
    """Have the kernel stop this child process when its parent dies, even if the parent is killed."""
    parent_death_signal = 1  # PR_SET_PDEATHSIG in <sys/prctl.h>
    LIBC.prctl(parent_death_signal, signal.SIGTERM)


class AgentSession:
    """One conversation with an agent, on the backend that its config names.

    Attributes:
        config: Agent config.
        executor: The agent's tool executor.
        record: Called with (role, text) for every tool call, reply and tool error; roles as in the manager's chat.
        session_id: Claude Code or Codex session ID; a session that exists already is resumed.
        on_session: Called with the ID that Codex gives a new session.
        transcript: JSONL file that receives the run's messages, tool calls and results (see new_transcript).
        backend: Conversation of a headless backend, held in memory, or None before the first message.
    """

    def __init__(self, config: dict, executor: ToolExecutor, record: Callable[[str, str], None], transcript: Path,
                 session_id: str | None = None, on_session: Callable[[str], None] = lambda session_id: None):
        self.config = config
        self.executor = executor
        self.record = record
        self.session_id = session_id
        self.on_session = on_session
        self.transcript = transcript
        self.backend = None

    def send(self, message: str) -> str:
        """Send the agent a message, wait until it is done, and return its final reply.

        Raises:
            Exception: The model could not be reached or gave up, for example at a usage limit.
        """
        if self.config["backend"] == "claude_code":
            return self._send_claude_code(message)
        if self.config["backend"] == "codex":
            return self._send_codex(message)
        if self.backend is None:
            if self.config["backend"] == "anthropic":
                from reality_builder.agent.backend_anthropic import AnthropicBackend as Backend
            elif self.config["backend"] == "openai":
                from reality_builder.agent.backend_openai import OpenAIBackend as Backend
            else:
                raise ValueError(f"unknown backend '{self.config['backend']}'")
            self.backend = Backend(self.config)
        self.executor.on_tool = lambda name, data, result: self.record("error" if result.is_error else "tool", describe_tool(name, data))
        result = self.backend.run(self.executor, message, self.transcript)
        reply = result.get("summary") or f"(stopped: {result['status']})"
        self.record("assistant", reply)
        return reply

    def claude_command(self, message: str, tools: Sequence[str], *options: str) -> list[str]:
        """Command line that opens the session, or resumes it, with a message."""
        session = "--resume" if claude_code_transcript(self.session_id) else "--session-id"
        directories = [part for path in self.executor.readable_directories for part in ("--add-dir", str(path))]
        return ["claude", *options, session, self.session_id, "--model", self.config["model"], "--effort", self.config["effort"],
                "--allowedTools", *tools, *directories, "--append-system-prompt", self.executor.system_prompt, "--", message]

    def codex_command(self, message: str, *options: str) -> list[str]:
        """Command line that opens the Codex session, or resumes it, with a message; it also writes the session's rules file.

        Codex reads .codex/rules/ only in a folder that the user trusts: `codex exec --trust` records
        that in the user's Codex config, and the terminal interface asks.
        """
        rules = self.executor.workspace / ".codex" / "rules" / "reality_builder.rules"
        rules.parent.mkdir(parents=True, exist_ok=True)
        rules.write_text("".join(f"prefix_rule(pattern={json.dumps(pattern)})\n" for pattern in self.executor.codex_rules))
        settings = {
            "model_reasoning_effort": self.config["effort"], "web_search": "live",
            "developer_instructions": f"{self.executor.system_prompt}\nYou may also read: {', '.join(map(str, self.executor.readable_directories))}",
        }
        overrides = [part for key, value in settings.items() for part in ("-c", f"{key}={json.dumps(value, ensure_ascii=False)}")]
        resume = ["resume", self.session_id] if self.session_id and codex_transcript(self.session_id) else []
        return ["codex", *options, "--sandbox", self.executor.codex_sandbox, "--model", self.config["model"], *overrides, *resume, "--", message]

    def open_interactive(self, message: str) -> None:
        """Run the interface of Claude Code or Codex in this terminal; it asks before it runs any command but wtools and wgit."""
        codex, started = self.config["backend"] == "codex", time.time()
        command = self.codex_command(message) if codex else self.claude_command(message, WORKER_CLAUDE_CODE_TOOLS[:2])
        subprocess.run(command, cwd=self.executor.workspace, env=agent_environment(), preexec_fn=stop_with_parent)
        session = latest_codex_transcript(self.executor.workspace, started) if codex else claude_code_transcript(self.session_id)
        if session:
            shutil.copyfile(session, self.transcript)

    def _stream(self, command: list[str], handle: Callable[[dict], None]) -> tuple[bool, str]:
        """Run a command that prints JSON events, saving each one to the transcript and passing it to handle.

        Returns:
            Whether the command succeeded, and what it printed besides events.
        """
        process = subprocess.Popen(command, cwd=self.executor.workspace, env=agent_environment(), stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=stop_with_parent)
        other_output = ""
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                other_output += line
                continue
            save_transcript(self.transcript, event)
            handle(event)
        return process.wait() == 0, other_output

    def _send_claude_code(self, message: str) -> str:
        """Run Claude Code in print mode on a message, recording its tool calls and replies as they stream."""
        result = {}

        def handle(event: dict) -> None:
            if event.get("type") == "assistant":
                for block in event["message"].get("content", []):
                    if block["type"] == "tool_use":
                        self.record("tool", describe_tool(block["name"], block["input"]))
                    elif block["type"] == "text" and block["text"].strip():
                        self.record("assistant", block["text"].strip())
            elif event.get("type") == "result":
                result.update(event)
                usage = event.get("usage", {})
                self.executor.log_answer(self.config["model"], total_input_tokens(usage), usage.get("output_tokens", 0),
                                         event.get("total_cost_usd", 0.0), event.get("duration_ms", 0) / 1000)

        succeeded, other_output = self._stream(
            self.claude_command(message, self.executor.claude_code_tools, "-p", "--output-format", "stream-json", "--verbose"), handle)
        if not succeeded or result.get("is_error"):
            raise RuntimeError(f"Claude Code failed: {str(result.get('result') or other_output)[-2000:].strip()}")
        return str(result.get("result", ""))

    def _send_codex(self, message: str) -> str:
        """Run `codex exec` on a message, recording its tool calls and replies as they stream."""
        answer, started = {"reply": "", "error": ""}, time.time()

        def handle(event: dict) -> None:
            if event["type"] == "thread.started":
                self.session_id = event["thread_id"]
                self.on_session(self.session_id)
            elif event["type"] == "item.completed":
                kind, text = describe_codex_item(event["item"])
                if kind:
                    self.record("assistant" if kind == "message" else "tool", text)
                if kind == "message":
                    answer["reply"] = text
            elif event["type"] == "turn.completed":
                usage = event["usage"]
                self.executor.log_answer(self.config["model"], usage["input_tokens"], usage["output_tokens"],
                                         codex_usage_cost(usage, self.config["pricing"]), time.time() - started)
            elif event["type"] == "turn.failed":
                answer["error"] = event["error"]["message"]

        options = ("exec", "--json", "--trust", "--skip-git-repo-check", "-c", 'approval_policy="never"')
        succeeded, other_output = self._stream(self.codex_command(message, *options), handle)
        if not succeeded or answer["error"]:
            raise RuntimeError(f"Codex failed: {(answer['error'] or other_output)[-2000:].strip()}")
        return answer["reply"]


def load_agent_config(agent_config: Path) -> dict:
    """Load an agent config and give its asset cache to every wtools and wgit command that the agent runs."""
    config = OmegaConf.to_container(OmegaConf.load(agent_config), resolve=True)
    Path(config["asset_cache"]).mkdir(parents=True, exist_ok=True)
    os.environ["REALITY_BUILDER_ASSET_CACHE"] = config["asset_cache"]
    return config


def run_worker(agent_config: Path, workspace: Path, task: str | None = None, headless: bool = False) -> None:
    """Run a worker on one task in this process.

    The workspace path, its editable and read-only tiles and the asset cache are appended to the
    task. A worker on the Claude or OpenAI API charges every response to the workspace ledger;
    a Claude Code or Codex session is told to charge its own transcript with `wgit usage` before each commit.

    Args:
        agent_config: Agent config.
        workspace: The wgit workspace, with pulled tiles.
        task: Task text; None uses DEFAULT_TASK.
        headless: Run Claude Code or Codex without its interface; the other backends are always headless.

    Raises:
        RuntimeError: A worker is already running in the workspace.
    """
    config = load_agent_config(agent_config)
    executor = ToolExecutor(workspace)
    world, status = executor.world, executor.world.status()
    task = (f"{task or DEFAULT_TASK}\n\nWorkspace: {executor.workspace}\nEditable tiles: {', '.join(status['editable'])}\n"
            f"Read-only tiles: {', '.join(status['readonly'])}\nAsset cache: {config['asset_cache']}")
    transcript, session_id = new_transcript(world.api, world.state["name"]), None
    if config["backend"] == "claude_code":
        session_id = str(uuid.uuid4())
        task += ("\n\nBefore each wgit commit, charge this session's tokens with "
                 f"`wgit usage --claude_code_transcript ~/.claude/projects/*/{session_id}.jsonl`.")
    elif config["backend"] == "codex":
        task += "\n\nBefore each wgit commit, charge this session's tokens with `wgit usage --codex_session`."
    session = AgentSession(config, executor, lambda role, text: print(f"[{role}] {text}", flush=True), transcript, session_id)
    with agent_run(world.api, world.state_dir, world.state["name"], agent_config, config["backend"], transcript, session_id) as run:
        if run is None:
            raise RuntimeError(f"A worker is already running in {workspace}")
        if config["backend"] in ("claude_code", "codex") and not headless:
            session.open_interactive(task)
        else:
            run["summary"] = session.send(task)


class Manager:
    """The manager agent at work on a world.

        event log ──> new events ──> one message to the agent ──> position saved in session.json
            ^                                     │
            └── workers push and finish <── wgit start-worker, review, accept

    The position is saved only once the agent has answered, so events that a crash or a failed
    answer interrupted are read again.

    Attributes:
        api: World API.
        session: The conversation with the agent.
        state: Contents of session.json.
        poll_seconds: How often the event log and the workers are checked.
    """

    def __init__(self, config: dict, world_dir: Path, workspaces_dir: Path, poll_seconds: float = 10.0):
        self.api = WorldAPI(world_dir)
        self.poll_seconds = poll_seconds
        self.state = read_session(self.api.world_dir)
        self.save(session_id=self.state["session_id"] or str(uuid.uuid4()))
        self.session = AgentSession(config, ManagerToolExecutor(world_dir, workspaces_dir), self.record,
                                    new_transcript(self.api, "manager"), self.state["session_id"],
                                    on_session=lambda session_id: self.save(session_id=session_id))

    def save(self, **changes) -> None:
        """Update session.json."""
        self.state |= changes
        write_json(manager_dir(self.api.world_dir) / "session.json", self.state)

    def record(self, role: str, text: str) -> None:
        """Add an entry to the chat and print it."""
        record_chat(self.api.world_dir, role, text)
        print(f"[{role}] {text}", flush=True)

    def news(self) -> tuple[list[dict], int]:
        """Events the manager has yet to act on, and the position after them.

        These are the owner's messages and decisions, new revisions, and runs that finished or
        crashed. What the manager did itself is no news.
        """
        events, position = self.api.read_events(self.state["events_read"])
        return [e for e in events if e["by"] == "owner" or (e["by"] != "manager" and e["kind"] in ("push", "finish", "crash"))], position

    def run(self) -> None:
        """Act on events until there are none left and no worker is running.

        A failed answer is tried again after the waits of RETRY_MINUTES, or as soon as the
        owner sends another message.

        Raises:
            Exception: The last retry failed; the events stay unread for the next run.
        """
        failures, retry_at, tried = 0, 0.0, 0
        while True:
            running = running_workers(self.api)
            events, position = self.news()
            if not events:
                if position > self.state["events_read"]:
                    self.save(events_read=position)
                if not running:
                    return
            elif time.time() >= retry_at or any(e["kind"] == "message" for e in self.api.read_events(tried)[0]):
                try:
                    self.answer(events, repeated=position == tried)
                    self.save(events_read=position)
                    failures = 0
                    continue
                except Exception as error:  # noqa: BLE001 - whatever failed, the events must not be lost
                    if failures == len(RETRY_MINUTES):
                        raise
                    self.record("error", f"{error}\nTrying again in {RETRY_MINUTES[failures]} min, or when you send a message.")
                    retry_at, tried = time.time() + 60 * RETRY_MINUTES[failures], position
                    failures += 1
            time.sleep(self.poll_seconds)

    def answer(self, events: list[dict], repeated: bool = False) -> None:
        """Send the agent the events as one message; a repeated attempt is not shown again in the chat."""
        happened = "\n".join(f"{e['by']} {describe_event(e)}" for e in events if e["kind"] != "message")
        if happened and not repeated:
            self.record("event", happened)
        parts = [f"World events since you last heard:\n{happened}"] if happened else []
        self.session.send("\n\n".join(parts + [e["text"] for e in events if e["kind"] == "message"]))


def run_manager(agent_config: Path, world_dir: Path, workspaces_dir: Path | None = None, task: str | None = None,
                poll_seconds: float = 10.0) -> None:
    """Run the manager of a world in this process until nothing is left to do.

    Args:
        agent_config: Agent config.
        world_dir: World directory.
        workspaces_dir: Where new workers' workspaces go; None uses workspaces/ next to the worlds folder.
        task: The owner's goal; None goes on with the events that no manager has acted on.
        poll_seconds: How often the manager checks for events and crashed workers while it waits.
    """
    config = load_agent_config(agent_config)
    api = WorldAPI(world_dir)
    directory = manager_dir(api.world_dir)
    directory.mkdir(exist_ok=True)
    if task:
        send_message(api, task)
    while True:
        with agent_run(api, directory, "manager", agent_config, config["backend"]) as run:
            if run is None:
                print("The manager of this world is already running, and reads the task next.")
                return
            manager = Manager(config, api.world_dir, workspaces_dir or api.world_dir.parent.parent / "workspaces", poll_seconds)
            manager.run()
        # Whoever sent a message while the run was ending found it running and did not start another.
        if not manager.news()[0]:
            return


def new_transcript(api: WorldAPI, name: str) -> Path:
    """Path of a run's transcript, transcripts/<name>_<start time>.jsonl in the world directory.

    It holds everything the agent said, did and saw, with times, so a run can be replayed: a
    Claude Code or Codex session's events as they stream, or the responses and tool calls of a
    loop on an API.
    """
    directory = api.world_dir / "transcripts"
    directory.mkdir(exist_ok=True)
    return directory / f"{name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.jsonl"


def save_transcript(path: Path, record: dict) -> None:
    """Append one record, stamped with the current UTC time, to a JSONL transcript."""
    with open(path, "a") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}, default=str) + "\n")
