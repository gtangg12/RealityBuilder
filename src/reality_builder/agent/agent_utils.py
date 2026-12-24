"""Start, stop and follow the agents of a world, pass messages to the manager, and account for token costs.

Every agent is a process of its own, started by scripts/run_workflow.py, and the agents, the
viewer and wgit share only files. An agent has a directory for its run, .wgit/ in a worker's
workspace and manager/ in the world directory for the manager:

    run.json    process ID, agent config, start time, transcript, and how the run ended
    run.lock    locked by the process while it runs
    run.log     output of a run started in the background

The kernel drops the lock when the process ends, however it ends. A run whose lock is free
and that has no outcome in run.json therefore crashed. A run that ends by itself writes its
outcome and logs a finish event; for a run that crashed, whoever notices first does both:
the manager, which checks its workers every few seconds, or the agent's next run.

The owner's messages to the manager are events in the world's event log (see world_api), so
they wait there until a manager reads them. manager/ also holds the chat that the viewer
shows (chat.jsonl), with one line per message, tool call, reply and error,

    {"time": seconds since the epoch, "role": "user" | "event" | "assistant" | "tool" | "error", "text": ...}

and session.json, the manager's Claude Code or Codex session and how far it has read the event log.

The activity feed merges the event log with the latest run of every worker, whose transcript
holds the time of every tool call and message.
"""

import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.cli.world_git_utils import write_json
from reality_builder.geo import geohash

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AGENT_CONFIG = REPO_ROOT / "configs/agent/claude_code_opus_5_6.yaml"
# Characters of an agent's final message, or of a crashed agent's output, kept in the event log.
SUMMARY_CHARACTERS = 1500
IMAGE_PATH = re.compile(r"[\w./~-]+\.png")
EVENT_PHRASES = {
    "push": "pushed", "approve": "approved", "request_changes": "requested changes on", "merge": "merged", "close": "closed",
    "start": "started a run", "finish": "finished its run", "stop": "was stopped", "crash": "crashed", "message": "told the manager",
}


# Runs --------------------------------------------------------------------------------------


def manager_dir(world_dir: Path) -> Path:
    """Directory of the manager's run, chat and checkout."""
    return Path(world_dir) / "manager"


def agent_environment() -> dict:
    """The current environment with this Python environment's wgit and wtools first on PATH."""
    return {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}


def is_running(directory: Path) -> bool:
    """Whether a process holds the run lock of an agent's directory."""
    path = Path(directory) / "run.lock"
    if not path.exists():
        return False
    with open(path) as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


@contextmanager
def run_lock(directory: Path, seconds: float = 2.0):
    """Context manager holding an agent's run lock; gives False if another process keeps it.

    is_running takes the lock for an instant to test it, so a failed attempt is repeated for a
    few seconds.
    """
    with open(Path(directory) / "run.lock", "w") as handle:
        deadline, held = time.monotonic() + seconds, False
        while not held and time.monotonic() < deadline:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
            except BlockingIOError:
                time.sleep(0.05)
        yield held


@contextmanager
def agent_run(api: WorldAPI, directory: Path, name: str, agent_config: Path, backend: str, transcript: Path | None = None,
              session_id: str | None = None):
    """Make the current process an agent's run: lock and record it, and log its start and how it ends.

    Args:
        api: World API.
        directory: The agent's run directory.
        name: Worker name, or "manager".
        agent_config: Agent config of the run.
        backend: The config's backend: anthropic, openai, claude_code or codex.
        transcript: The run's transcript.
        session_id: Claude Code session ID, or None.

    Yields:
        A dict whose "summary" goes into the finish event, or None if the agent is already running.
    """
    with run_lock(directory) as held:
        if not held:
            yield None
            return
        end_run(api, directory, name, "crash", log_tail(directory))  # the last run, if nobody noticed that it crashed
        write_json(Path(directory) / "run.json", {
            "pid": os.getpid(), "agent_config": str(Path(agent_config).resolve()), "backend": backend, "started": time.time(),
            "transcript": str(transcript) if transcript else None, "session_id": session_id, "outcome": None})
        api.log_event("start", name)
        run = {"summary": ""}
        try:
            yield run
        except KeyboardInterrupt:
            end_run(api, directory, name, "stop")
            raise
        except BaseException as error:
            end_run(api, directory, name, "crash", f"{type(error).__name__}: {error}")
            raise
        end_run(api, directory, name, "finish", run["summary"])


def end_run(api: WorldAPI, directory: Path, name: str, outcome: str, text: str = "") -> None:
    """Record how an agent's latest run ended and log it, unless that has been done.

    Args:
        api: World API.
        directory: The agent's run directory.
        name: Worker name, or "manager".
        outcome: finish, stop or crash.
        text: Final message or output; its last SUMMARY_CHARACTERS go into the event.
    """
    path = Path(directory) / "run.json"
    with api.lock():
        record = json.loads(path.read_text()) if path.exists() else None
        if record and record["outcome"] is None:
            api.append_event(outcome, name, text.strip()[-SUMMARY_CHARACTERS:])
            write_json(path, {**record, "outcome": outcome})


def read_run(directory: Path) -> dict | None:
    """An agent's latest run.json with "running" added, or None if it never ran."""
    path = Path(directory) / "run.json"
    return {**json.loads(path.read_text()), "running": is_running(directory)} if path.exists() else None


def run_config(directory: Path) -> Path:
    """Agent config of the latest run in a run directory, or DEFAULT_AGENT_CONFIG if there is none."""
    run = read_run(directory)
    return Path(run["agent_config"]) if run and Path(run["agent_config"]).exists() else DEFAULT_AGENT_CONFIG


def log_tail(directory: Path) -> str:
    """The end of the output of an agent's background runs."""
    path = Path(directory) / "run.log"
    return path.read_text(errors="replace")[-SUMMARY_CHARACTERS:] if path.exists() else ""


def start_run(directory: Path, arguments: list[str]) -> int:
    """Start run_workflow.py in the background, in a session of its own, and wait until its run is recorded.

    Args:
        directory: The agent's run directory, which gets the output.
        arguments: Arguments of run_workflow.py.

    Returns:
        The process ID.

    Raises:
        RuntimeError: The process failed before it recorded its run.
    """
    with open(Path(directory) / "run.log", "a") as output:
        process = subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / "run_workflow.py"), *arguments], cwd=REPO_ROOT,
                                   env=agent_environment(), stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    while (read_run(directory) or {}).get("pid") != process.pid:
        if process.poll() is not None:
            if process.returncode:
                raise RuntimeError(f"run_workflow.py failed:\n{log_tail(directory)}")
            break
        time.sleep(0.1)
    return process.pid


def start_worker(world_dir: Path, name: str, agent_config: Path | None = None, workspace: Path | None = None,
                 tiles: list[str] | None = None, task: str | None = None) -> dict:
    """Start a worker agent in the background, or restart a registered one.

    A new worker gets a workspace cloned at `workspace` and the tiles it is assigned. A
    registered worker restarts in its own workspace, and tiles, if given, are added to its
    editable tiles.

    Args:
        world_dir: World directory.
        name: Worker name.
        agent_config: Agent config; None uses that of the world's latest manager, or DEFAULT_AGENT_CONFIG if it never had one.
        workspace: Workspace of a new worker; a registered worker keeps its own.
        tiles: Geohashes to make editable; required for a new worker.
        task: Task text; None uses the worker's default task.

    Returns:
        {"name", "workspace", "pid", "editable", "log"}.

    Raises:
        ValueError: The name is taken by the manager or the owner, a new worker lacks a workspace
            or tiles, a tile is editable by another worker that is running or has an open pull
            request, the workspace belongs to another world, or the worker is already running.
    """
    if name in ("manager", "owner"):
        raise ValueError(f"{name} is not a worker's name")
    api = WorldAPI(world_dir)
    record = next((w for w in api.workers() if w["name"] == name), None)
    if record is None and (workspace is None or not tiles):
        raise ValueError(f"{name} is a new worker: give it a workspace and tiles")
    workspace = Path(record["workspace"] if record else workspace).expanduser().resolve()
    world = WorldGit(workspace) if (workspace / ".wgit").is_dir() else WorldGit.clone(world_dir, workspace, name)
    if world.api.world_dir != api.world_dir:
        raise ValueError(f"{workspace} is a workspace of {world.api.world_dir}")
    if is_running(world.state_dir):
        raise ValueError(f"{name} is already running")
    if tiles:
        held = {t for w in world_workers(api) if w["name"] != name and ((w["run"] and w["run"]["running"]) or w["pull"])
                for t in w["editable"]}
        if held & set(tiles):
            raise ValueError(f"Tiles {sorted(held & set(tiles))} are editable by a worker that is running or has an open pull request")
        world.pull(geohash.region(tiles))
    agent_config = agent_config or run_config(manager_dir(world_dir))
    pid = start_run(world.state_dir, ["--agent_config", str(Path(agent_config).resolve()), "--workspace", str(workspace), "--headless",
                                      *([f"--task={task}"] if task else [])])
    return {"name": name, "workspace": str(workspace), "pid": pid, "editable": world.state["editable"],
            "log": str(world.state_dir / "run.log")}


def start_manager(world_dir: Path, agent_config: Path, workspaces_dir: Path) -> None:
    """Start the manager of a world in the background, unless it is running."""
    directory = manager_dir(world_dir)
    if not is_running(directory):
        start_run(directory, ["--agent_config", str(Path(agent_config).resolve()), "--world_dir", str(world_dir),
                              "--workspaces_dir", str(workspaces_dir)])


def stop_run(api: WorldAPI, name: str) -> dict:
    """Stop a running worker, or the manager; stopping the manager leaves its workers running.

    A background run leads its own process group, so its tool processes (Blender renders) stop
    with it; any other run gets the signal alone.

    Args:
        api: World API.
        name: Worker name, or "manager".

    Returns:
        {"stopped": process ID} or {"stopped": None} if it was not running.

    Raises:
        ValueError: The world has no such worker.
    """
    workspaces = {w["name"]: Path(w["workspace"]) / ".wgit" for w in api.workers()}
    if name != "manager" and name not in workspaces:
        raise ValueError(f"No worker named {name}")
    directory = manager_dir(api.world_dir) if name == "manager" else workspaces[name]
    run = read_run(directory)
    if not run or not run["running"]:
        return {"stopped": None}
    end_run(api, directory, name, "stop")
    try:
        if os.getpgid(run["pid"]) == run["pid"]:
            os.killpg(run["pid"], signal.SIGTERM)
        else:
            os.kill(run["pid"], signal.SIGTERM)
    except ProcessLookupError:  # it ended meanwhile
        pass
    return {"stopped": run["pid"]}


def running_workers(api: WorldAPI) -> list[str]:
    """Names of the workers that are running; logs a crash for every worker that died in the middle of its run."""
    running = []
    for worker in api.workers():
        directory = Path(worker["workspace"]) / ".wgit"
        run = read_run(directory)
        if run and run["running"]:
            running.append(worker["name"])
        elif run and run["outcome"] is None:
            end_run(api, directory, worker["name"], "crash", log_tail(directory))
    return running


def world_workers(api: WorldAPI) -> list[dict]:
    """Every registered worker: name, workspace, branch, editable and read-only tiles, latest run and open pull request."""
    open_pulls = {p["branch"]: p for p in api.pull_requests() if p["status"] in ("open", "approved", "changes_requested")}
    workers = []
    for record in api.workers():
        state = json.loads((Path(record["workspace"]) / ".wgit" / "state.json").read_text())
        pull = open_pulls.get(record["branch"])
        workers.append({**record, "editable": state["editable"], "readonly": state["readonly"], "run": read_run(Path(record["workspace"]) / ".wgit"),
                        "pull": {k: pull[k] for k in ("id", "title", "status")} if pull else None})
    return workers


# Manager chat ------------------------------------------------------------------------------


def record_chat(world_dir: Path, role: str, text: str) -> None:
    """Append one entry to the manager's chat."""
    with open(manager_dir(world_dir) / "chat.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "role": role, "text": text}) + "\n")


def read_chat(api: WorldAPI, since: int = 0) -> dict:
    """The manager's chat and state.

    Args:
        api: World API.
        since: Index of the first entry to return.

    Returns:
        {"entries", "next": index to pass next time, "running": the manager runs, "busy": it runs
        and has events to act on, "crashed": its last run crashed}.
    """
    directory = manager_dir(api.world_dir)
    path = directory / "chat.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    run = read_run(directory)
    running = bool(run and run["running"])
    unread = api.events_path.exists() and api.events_path.stat().st_size > read_session(api.world_dir)["events_read"]
    return {"entries": [json.loads(line) for line in lines[since:]], "next": len(lines), "running": running, "busy": running and unread,
            "crashed": bool(run) and not running and run["outcome"] in (None, "crash")}


def send_message(api: WorldAPI, text: str) -> None:
    """Leave the owner's message to the manager in the chat and the event log, where the manager finds it.

    Raises:
        ValueError: The message is empty.
    """
    if not text.strip():
        raise ValueError("Empty message")
    manager_dir(api.world_dir).mkdir(exist_ok=True)
    record_chat(api.world_dir, "user", text)
    api.log_event("message", "owner", text)


def read_session(world_dir: Path) -> dict:
    """The manager's session.json: its Claude Code or Codex session ID and the position up to which it has acted on the event log."""
    path = manager_dir(world_dir) / "session.json"
    return {"session_id": None, "events_read": 0, **(json.loads(path.read_text()) if path.exists() else {})}


# Activity ----------------------------------------------------------------------------------


def parse_time(text: str) -> float:
    """Seconds since the epoch of an ISO 8601 time; a trailing Z means UTC."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def describe_tool(name: str, data: dict) -> str:
    """One line for a tool call: the command it ran or the file it touched."""
    if name in ("wtools", "wgit"):
        return f"{name} {shlex.join(data.get('args', []))}"
    if name == "Bash":
        return data.get("command", "")
    path = data.get("path") or data.get("file_path")
    return f"{name} {path}" if path else name


def output_images(output: str, workspace: Path) -> list[str]:
    """Existing .png files named in a tool's output, as absolute paths."""
    paths = [(workspace / p).resolve() for p in dict.fromkeys(IMAGE_PATH.findall(output))]
    return [str(p) for p in paths if p.is_file()]


def describe_event(event: dict) -> str:
    """What an entry of the event log says its author did, such as "approved PR #5: Tracks match the aerial"."""
    pull = f" PR #{event['pull_id']}" if "pull_id" in event else ""
    return f"{EVENT_PHRASES[event['kind']]}{pull}" + (f": {event['text']}" if event["text"] else "")


def headless_events(transcript: Path, workspace: Path) -> list[dict]:
    """Events of a headless run (backend_anthropic.py or backend_openai.py records)."""
    events = []
    for line in transcript.read_text().splitlines():
        record = json.loads(line)
        time = parse_time(record["time"])
        if record["role"] == "tool":
            events.append({"time": time, "kind": "tool", "text": describe_tool(record["name"], record["input"]),
                           "error": record["is_error"], "images": output_images(record["output"], workspace)})
        elif record["role"] == "assistant":
            # Claude content blocks, or OpenAI output items with output_text parts.
            parts = record.get("content") or [c for item in record.get("output", []) if item["type"] == "message" for c in item["content"]]
            text = "".join(p.get("text", "") for p in parts if p["type"] in ("text", "output_text")).strip()
            if text:
                events.append({"time": time, "kind": "message", "text": text})
    return events


def claude_code_transcript(session_id: str) -> Path | None:
    """Transcript of a Claude Code session on this machine, or None if the session never started."""
    return next(Path.home().glob(f".claude/projects/*/{session_id}.jsonl"), None)


def claude_code_events(transcript: Path) -> list[dict]:
    """Events of a Claude Code session: the tools it called and what it wrote."""
    events = []
    for line in transcript.read_text().splitlines():
        record = json.loads(line)
        if record.get("type") != "assistant" or "timestamp" not in record:
            continue
        time = parse_time(record["timestamp"])
        for block in record["message"].get("content", []):
            if block["type"] == "tool_use":
                events.append({"time": time, "kind": "tool", "text": describe_tool(block["name"], block["input"])})
            elif block["type"] == "text" and block["text"].strip():
                events.append({"time": time, "kind": "message", "text": block["text"].strip()})
    return events


def codex_transcript(session_id: str) -> Path | None:
    """Codex's own record of a session on this machine, or None if it has no such session."""
    return next(codex_sessions().glob(f"*/*/*/rollout-*-{session_id}.jsonl"), None)


def latest_codex_transcript(workspace: Path, since: float) -> Path | None:
    """Codex's own record of the newest session in a workspace that was written to after a time, or None."""
    for path in sorted(codex_sessions().glob("*/*/*/rollout-*.jsonl"), reverse=True):
        if path.stat().st_mtime >= since:
            with open(path) as handle:
                if json.loads(handle.readline())["payload"].get("cwd") == str(workspace):
                    return path
    return None


def codex_sessions() -> Path:
    """Folder of Codex's session records, in subfolders by date."""
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"


def describe_codex_item(item: dict) -> tuple[str | None, str]:
    """What an item of `codex exec --json` is: ("tool" or "message", text), or (None, "") for plans, reasoning and warnings."""
    if item["type"] == "agent_message":
        return "message", item["text"].strip()
    if item["type"] == "command_execution":
        return "tool", shlex.split(item["command"])[-1]  # it is wrapped as /bin/bash -lc '<command>'
    if item["type"] == "file_change":
        return "tool", f"Edit {', '.join(change['path'] for change in item['changes'])}"
    if item["type"] == "web_search":
        return "tool", f"web_search {item.get('query', '')}".strip()
    return ("tool", item["tool"]) if "tool" in item else (None, "")


def codex_events(transcript: Path, workspace: Path) -> list[dict]:
    """Events of a Codex run: the tools it called and what it wrote."""
    events = []
    for line in transcript.read_text().splitlines():
        record = json.loads(line)
        kind, text = describe_codex_item(record["item"]) if record["type"] == "item.completed" else (None, "")
        if kind:
            events.append({"time": parse_time(record["time"]), "kind": kind, "text": text, "error": record["item"].get("status") == "failed",
                           "images": output_images(record["item"].get("aggregated_output", ""), workspace)})
    return events


def agent_events(workspace: Path) -> list[dict]:
    """Events of the workspace's latest run, oldest first; empty if it never ran an agent."""
    run = read_run(Path(workspace) / ".wgit")
    if run is None:
        return []
    if run["session_id"]:
        transcript = claude_code_transcript(run["session_id"])
        return claude_code_events(transcript) if transcript else []
    transcript = Path(run["transcript"])
    if not transcript.exists():
        return []
    return (codex_events if run["backend"] == "codex" else headless_events)(transcript, Path(workspace))


def world_activity(api: WorldAPI, since: float = 0.0, agent: str | None = None, limit: int = 200) -> list[dict]:
    """What everyone in the world has been doing, oldest first.

    Args:
        api: World API.
        since: Only activity after this time (seconds since the epoch).
        agent: Only what this worker, the manager or the owner did; None for everyone.
        limit: Keep at most this many of the latest entries.

    Returns:
        Entries {"time": seconds since the epoch, "agent": name, "kind": "tool" | "message" | "world",
        "text": ...}, with "error" set for failures and "images" holding the absolute paths of the
        renders that a tool call wrote.
    """
    entries = [{"time": e["time"], "agent": e["by"], "kind": "world", "text": describe_event(e), "error": e["kind"] == "crash"}
               for e in api.read_events()[0]]
    for worker in api.workers():
        entries += [{**e, "agent": worker["name"]} for e in agent_events(Path(worker["workspace"]))]
    entries = sorted((e for e in entries if e["time"] > since and agent in (None, e["agent"])), key=lambda e: e["time"])
    return entries[-limit:]


# Token costs -------------------------------------------------------------------------------


def usage_cost(usage: dict, pricing: dict) -> float:
    """Dollar cost of one usage record; pricing is USD per million tokens.

    Args:
        usage: Claude API usage (input_tokens, output_tokens, cache_read_input_tokens,
            cache_creation_input_tokens and the per-TTL cache_creation split).
        pricing: input, output, cache_read, cache_write_5m and cache_write_1h; missing
            cache write prices fall back to the input price.

    Returns:
        Cost in USD.
    """
    per_token = {k: v / 1e6 for k, v in pricing.items()}
    cache_creation = usage.get("cache_creation") or {}
    write_1h = cache_creation.get("ephemeral_1h_input_tokens") or 0
    write_5m = cache_creation.get("ephemeral_5m_input_tokens")
    if write_5m is None:
        write_5m = (usage.get("cache_creation_input_tokens") or 0) - write_1h
    return (
        (usage.get("input_tokens") or 0) * per_token.get("input", 0)
        + (usage.get("output_tokens") or 0) * per_token.get("output", 0)
        + (usage.get("cache_read_input_tokens") or 0) * per_token.get("cache_read", 0)
        + write_5m * per_token.get("cache_write_5m", per_token.get("input", 0))
        + write_1h * per_token.get("cache_write_1h", per_token.get("input", 0))
    )


def total_input_tokens(usage: dict) -> int:
    """All input tokens of a usage record: uncached, cache writes and cache reads."""
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))


def claude_code_usage(transcript: Path, pricing: dict, since_line: int = 0) -> dict:
    """Sum assistant usage in a Claude Code transcript from a line offset onward.

    Claude Code writes one line per content block, repeating the message's usage, so
    records are deduplicated by message ID.

    Args:
        transcript: Claude Code session transcript (JSONL).
        pricing: USD per million tokens (see usage_cost).
        since_line: First line to read; earlier lines were already charged.

    Returns:
        Ledger entry fields (input_tokens, output_tokens, cost_usd, elapsed_seconds),
        `messages` (assistant messages counted) and `next_line`, the offset to pass next time.
    """
    messages, times = {}, []
    lines = Path(transcript).read_text().splitlines()
    for line in lines[since_line:]:
        record = json.loads(line)
        if "timestamp" in record:
            times.append(datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00")))
        message = record.get("message", {})
        if record.get("type") == "assistant" and "usage" in message:
            messages[message.get("id", len(messages))] = message["usage"]
    elapsed = (max(times) - min(times)).total_seconds() if len(times) > 1 else 0.0
    return {
        "input_tokens": sum(total_input_tokens(u) for u in messages.values()),
        "output_tokens": sum(u.get("output_tokens", 0) for u in messages.values()),
        "cost_usd": round(sum(usage_cost(u, pricing) for u in messages.values()), 4),
        "elapsed_seconds": round(elapsed, 1),
        "messages": len(messages),
        "next_line": len(lines),
    }


def codex_usage_cost(usage: dict, pricing: dict) -> float:
    """Dollar cost of a Codex usage record, whose input_tokens include the cached ones; pricing is USD per million tokens."""
    cached, written = usage.get("cached_input_tokens", 0), usage.get("cache_write_input_tokens", 0)
    return usage_cost({"input_tokens": usage["input_tokens"] - cached - written, "cache_read_input_tokens": cached,
                       "cache_creation_input_tokens": written, "output_tokens": usage["output_tokens"]}, pricing)


def codex_usage(transcript: Path, pricing: dict, since_line: int = 0) -> dict:
    """Usage in Codex's own record of a session from a line offset onward.

    After every model response, Codex writes a token_count event with the session's totals so
    far, so the usage is the difference between the last totals and those before the offset.

    Args:
        transcript: Codex session record (JSONL).
        pricing: USD per million tokens (see usage_cost).
        since_line: First line to read; earlier lines were already charged.

    Returns:
        The same fields as claude_code_usage.
    """
    fields = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens")
    before, totals, messages, times = dict.fromkeys(fields, 0), dict.fromkeys(fields, 0), 0, []
    lines = Path(transcript).read_text().splitlines()
    for number, line in enumerate(lines):
        record = json.loads(line)
        if number >= since_line:
            times.append(parse_time(record["timestamp"]))
        if record["type"] == "event_msg" and record["payload"]["type"] == "token_count" and record["payload"]["info"]:
            totals = {k: record["payload"]["info"]["total_token_usage"].get(k, 0) for k in fields}
            if number < since_line:
                before = totals
            else:
                messages += 1
    usage = {k: totals[k] - before[k] for k in fields}
    return {
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "cost_usd": round(codex_usage_cost(usage, pricing), 4),
        "elapsed_seconds": round(max(times) - min(times), 1) if times else 0.0,
        "messages": messages,
        "next_line": len(lines),
    }
