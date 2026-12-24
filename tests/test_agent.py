"""Test the agents' tool confinement, the manager's loop, and a whole workflow with stand-ins for Claude Code and Codex.

No model is called.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from shapely.geometry import box

from reality_builder.agent import agent as agent_module
from reality_builder.agent.agent import WORKER_TOOLS, AgentSession, Manager, ManagerToolExecutor, ToolExecutor, ToolResult, validate_input
from reality_builder.agent.agent_utils import manager_dir, read_chat, send_message
from reality_builder.cli import world_api
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit

REPO_ROOT = Path(__file__).resolve().parents[1]
BBOX = box(-122.3969, 37.7757, -122.3950, 37.7772)
# The two stand-ins below open their session as the real programs do. Claude Code is told its session's ID; Codex picks one,
# reports it, and here waits until the manager has saved it.
CLAUDE_CODE_SESSION = '''
resumed = "--resume" in sys.argv
session = sys.argv[sys.argv.index("--resume" if resumed else "--session-id") + 1]
transcript = Path.home() / ".claude/projects/test" / f"{session}.jsonl"
assert transcript.exists() == resumed
transcript.parent.mkdir(parents=True, exist_ok=True)
transcript.touch()

def answer(text):
    print(json.dumps({"type": "result", "result": text, "usage": {"output_tokens": 1}}))
'''
CODEX_SESSION = '''
resumed = "resume" in sys.argv
session = sys.argv[sys.argv.index("resume") + 1] if resumed else str(uuid.uuid4())
transcript = Path.home() / ".codex/sessions/2026/12/26" / f"rollout-2026-12-26T10-00-00-{session}.jsonl"
assert transcript.exists() == resumed and "wgit" in Path(".codex/rules/reality_builder.rules").read_text()
transcript.parent.mkdir(parents=True, exist_ok=True)
transcript.touch()
print(json.dumps({"type": "thread.started", "thread_id": session}), flush=True)
saved = Path("manager/session.json")
while saved.exists() and session not in saved.read_text():
    time.sleep(0.01)

def answer(text):
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}))
'''
# Stands in for the claude or codex command. The manager starts a worker for a goal, restarts it after a crash, and merges
# its pull request. Both agents are killed in the middle of their first answer.
STAND_IN = '''#!{python}
import json, os, signal, subprocess, sys, time, uuid
from pathlib import Path

message = sys.argv[-1]
{session}

def wgit(*args):
    subprocess.run(["wgit", *args], check=True, stdout=subprocess.DEVNULL)

def die_once():
    marker = Path.home() / f"killed_{{Path.cwd().name}}"
    if not marker.exists():
        marker.write_text(str(os.getpid()))
        os.kill(os.getppid(), signal.SIGKILL)
        signal.pause()  # until the kernel stops this process, since its parent is gone

die_once()
world = ["--world_dir", "{world}"]
start = ["start-worker", *world, "--name", "alice"]
if message.startswith("Build the platforms"):
    scene = Path("tiles/9q8yyv4/scene.py")
    scene.write_text(scene.read_text() + "\\n# platforms\\n")
    wgit("commit", "--message", "Platforms")
    wgit("push")
elif "Build the station" in message:
    wgit(*start, "--workspace", "{workspaces}/alice", "--tiles", "9q8yyv4", "--task", "Build the platforms")
elif "alice crashed" in message:
    wgit(*start, "--task", "Build the platforms")
if "alice pushed PR #1" in message:
    wgit("review", *world, "--pull_id", "1", "--approve", "--reviewer", "manager")
    wgit("accept", *world, "--pull_id", "1", "--reviewer", "manager")
answer("Done: " + message.splitlines()[0])
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(world_api, "fetch_osm", offline)
    monkeypatch.setattr(world_api, "build_tile_elevation", lambda *args, **kwargs: None)
    return WorldAPI.create(tmp_path / "world", "test", tmp_path / "tiles", -122.4194, 37.7749)


@pytest.fixture
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("REALITY_BUILDER_ASSET_CACHE", str(tmp_path / "assets"))
    (tmp_path / "assets" / "ambientcg" / "Bricks001").mkdir(parents=True)
    (tmp_path / "assets" / "ambientcg" / "Bricks001" / "download.yaml").write_text("name: ambientcg/Bricks001\n")
    workspace = tmp_path / "workspace"
    (workspace / ".wgit").mkdir(parents=True)
    for tile in ("9q8yyv4", "9q8yyv6"):
        (workspace / "tiles" / tile).mkdir(parents=True)
        (workspace / "tiles" / tile / "scene.py").write_text(f"# {tile}\n")
    state = {"world_dir": str(tmp_path / "world"), "name": "a", "branch": "pr/a", "editable": ["9q8yyv4"],
             "readonly": ["9q8yyv6"]}
    (workspace / ".wgit" / "state.json").write_text(json.dumps(state))
    (tmp_path / "world" / "repo").mkdir(parents=True)
    (tmp_path / "world" / "repo" / "world.yaml").write_text(f"tiles_dir: {tmp_path / 'tiles'}\norigin: {{lon: -122.4194, lat: 37.7749}}\n")
    return ToolExecutor(workspace)


def test_tool_schemas_validate():
    schema = next(t["input_schema"] for t in WORKER_TOOLS if t["name"] == "wtools")
    assert validate_input(schema, {"args": ["roads"]}) is None
    assert "missing" in validate_input(schema, {})
    assert "array" in validate_input(schema, {"args": "roads"})
    assert "list of strings" in validate_input(schema, {"args": [1]})


def test_writes_only_editable_tiles_and_notes(executor):
    assert not executor.execute("write_file", {"path": "tiles/9q8yyv4/scene.py", "content": "x"}).is_error
    assert executor.execute("write_file", {"path": "tiles/9q8yyv6/scene.py", "content": "x"}).is_error
    assert executor.execute("write_file", {"path": "../escape.py", "content": "x"}).is_error
    assert not executor.execute("write_file", {"path": ".wgit/notes.md", "content": "x"}).is_error


def test_asset_cache_is_readable_but_not_writable(executor):
    record = str(executor.asset_cache / "ambientcg" / "Bricks001" / "download.yaml")
    assert executor.execute("read_file", {"path": record}).text == "name: ambientcg/Bricks001\n"
    assert executor.execute("write_file", {"path": record, "content": "x"}).is_error
    (executor.asset_cache.parent / "secret.txt").write_text("x")
    assert executor.execute("read_file", {"path": str(executor.asset_cache / ".." / "secret.txt")}).is_error


def test_reads_stay_in_workspace_or_source(executor):
    assert executor.execute("read_file", {"path": "tiles/9q8yyv6/scene.py"}).text == "# 9q8yyv6\n"
    assert not executor.execute("read_file", {"path": "src/reality_builder/agent/agent.py"}).is_error
    assert executor.execute("read_file", {"path": "src/../pyproject.toml"}).is_error


def test_view_image_downscales(executor):
    Image.new("RGB", (3000, 1500)).save(executor.workspace / ".wgit" / "big.png")
    result = executor.execute("view_image", {"path": ".wgit/big.png"})
    assert result.text.endswith("(1568x784)") and result.images[0][0] == "image/png"


def test_manager_commands_and_unknown_tools_are_refused(executor):
    assert executor.execute("wgit", {"args": ["accept", "--pull_id", "1"]}).is_error
    assert executor.execute("delete_world", {}).is_error
    assert executor.execute("finish", {"summary": "done"}).finished


def test_manager_runs_world_commands_and_reads_without_writing(world, tmp_path, monkeypatch):
    agent = WorldGit.clone(world.world_dir, tmp_path / "workspaces" / "alice", "alice")
    agent.pull(box(-122.3969, 37.7757, -122.3950, 37.7772))
    executor = ManagerToolExecutor(world.world_dir, tmp_path / "workspaces")
    calls = []
    monkeypatch.setattr(executor, "_command", lambda program, args: calls.append([program, *args]) or ToolResult("{}"))
    assert not executor.execute("wgit", {"args": ["review", "--pull_id", "1", "--approve"]}).is_error
    assert calls == [["wgit", "review", "--world_dir", str(world.world_dir), "--pull_id", "1", "--approve", "--reviewer", "manager"]]
    for args in (["commit", "--message", "x"], ["push"], []):
        assert executor.execute("wgit", {"args": args}).is_error
    assert "tiles_dir" in executor.execute("read_file", {"path": "repo/world.yaml"}).text
    assert "def build" in executor.execute("read_file", {"path": str(agent.tile_path("9q8yyv4") / "scene.py")}).text
    assert not executor.execute("read_file", {"path": "src/reality_builder/agent/agent.py"}).is_error
    assert executor.execute("read_file", {"path": "../tiles/9q8yyv4/scene.py"}).is_error
    assert executor.execute("write_file", {"path": "repo/world.yaml", "content": ""}).is_error
    assert str(world.world_dir) in executor.system_prompt


def test_manager_applies_a_pull_request_in_its_own_checkout(world, tmp_path):
    agent = WorldGit.clone(world.world_dir, tmp_path / "workspaces" / "alice", "alice")
    agent.pull(box(-122.3969, 37.7757, -122.3950, 37.7772))
    scene = agent.tile_path("9q8yyv4") / "scene.py"
    before = scene.read_text()
    scene.write_text(before + "\n# station\n")
    agent.commit("Station")
    agent.push()

    executor = ManagerToolExecutor(world.world_dir, tmp_path / "workspaces")
    checkout = str(executor.checkout)
    reviewed = executor.checkout / "tiles" / "9q8yyv4" / "scene.py"
    assert not executor.execute("wgit", {"args": ["pull", "--workspace", checkout, "--tiles", "9q8yyv4"]}).is_error
    assert reviewed.read_text() == before
    assert not executor.execute("git", {"args": ["-C", checkout, "merge", "--squash", "origin/pr/alice"]}).is_error
    assert reviewed.read_text() == scene.read_text()
    assert not executor.execute("git", {"args": ["-C", checkout, "reset", "--hard"]}).is_error
    assert reviewed.read_text() == before
    assert not executor.execute("wtools", {"args": ["--workspace", checkout, "locate", "--xy", "0,0"]}).is_error

    for name, args in (("git", ["-C", str(world.repo), "reset", "--hard"]), ("git", ["-C", checkout, "push"]),
                       ("wgit", ["pull", "--workspace", str(agent.workspace), "--tiles", "9q8yyv4"]),
                       ("wtools", ["--workspace", str(agent.workspace), "overview"])):
        assert executor.execute(name, {"args": args}).is_error
    assert [w["name"] for w in world.workers()] == ["alice"]


@pytest.fixture
def manager(world, tmp_path, monkeypatch):
    manager_dir(world.world_dir).mkdir()
    manager = Manager({"backend": "claude_code"}, world.world_dir, tmp_path / "workspaces", poll_seconds=0.01)
    manager.sent = []
    monkeypatch.setattr(manager.session, "send", manager.sent.append)
    return manager


def test_manager_acts_on_news_and_stops_when_nothing_is_left(world, tmp_path, manager):
    send_message(world, "Build the station")
    manager.run()
    assert manager.sent == ["Build the station"]
    # Its own reviews and starts are no news; a worker's run and the owner's decisions are.
    world.log_event("start", "alice")
    world.log_event("merge", "manager")
    world.log_event("finish", "alice", "Opened a pull request.")
    world.log_event("request_changes", "owner", "too dark")
    manager.run()
    assert manager.sent[1:] == ["World events since you last heard:\nalice finished its run: Opened a pull request.\n"
                                "owner requested changes on: too dark"]
    manager.run()
    assert len(manager.sent) == 2 and manager.state["events_read"] == world.events_path.stat().st_size


def test_failed_answer_is_repeated_and_never_lost(world, tmp_path, manager, monkeypatch):
    attempts = []

    def send(message):
        attempts.append(message)
        if len(attempts) < 3:
            raise RuntimeError("usage limit reached")

    monkeypatch.setattr(manager.session, "send", send)
    monkeypatch.setattr(agent_module, "RETRY_MINUTES", (0.0001, 0.0001))
    send_message(world, "Build the station")
    manager.run()
    assert attempts == ["Build the station"] * 3 and manager.news()[0] == []
    assert [e["role"] for e in read_chat(world)["entries"]] == ["user", "error", "error"]

    # Without a retry left the manager gives up, and the next one reads the message again.
    attempts.clear()
    monkeypatch.setattr(agent_module, "RETRY_MINUTES", ())
    send_message(world, "Add the clock")
    with pytest.raises(RuntimeError, match="usage limit"):
        manager.run()
    assert [e["text"] for e in Manager({"backend": "claude_code"}, world.world_dir, tmp_path / "workspaces").news()[0]] == ["Add the clock"]


def test_message_ends_the_wait_after_a_failed_answer(world, manager, monkeypatch):
    def send(message):
        manager.sent.append(message)
        if len(manager.sent) == 1:
            send_message(world, "I raised the limit")
            raise RuntimeError("usage limit reached")

    monkeypatch.setattr(manager.session, "send", send)
    send_message(world, "Build the station")
    manager.run()  # would otherwise wait for a minute
    assert manager.sent[1] == "Build the station\n\nI raised the limit"


def test_codex_runs_commands_outside_its_sandbox_only_by_rule(executor, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    config = {"backend": "codex", "model": "stand-in", "effort": "low"}
    session = AgentSession(config, executor, lambda role, text: None, tmp_path / "transcript.jsonl", "abc")
    command = session.codex_command("- Build it", "exec")
    assert command[:4] == ["codex", "exec", "--sandbox", "workspace-write"] and command[-2:] == ["--", "- Build it"]
    rules = (executor.workspace / ".codex/rules/reality_builder.rules").read_text().splitlines()
    assert rules[0] == 'prefix_rule(pattern=["wtools"])' and '"push"' in rules[1] and '"accept"' not in rules[1]

    # The session is resumed once Codex has a record of it.
    assert "resume" not in command
    record = tmp_path / "codex/sessions/2026/12/26/rollout-2026-12-26T10-00-00-abc.jsonl"
    record.parent.mkdir(parents=True)
    record.touch()
    assert session.codex_command("Go on")[-4:] == ["resume", "abc", "--", "Go on"]


@pytest.mark.parametrize("backend, program, session", [("claude_code", "claude", CLAUDE_CODE_SESSION), ("codex", "codex", CODEX_SESSION)])
def test_workflow_survives_crashes_of_the_manager_and_a_worker(world, tmp_path, backend, program, session):
    WorldGit.clone(world.world_dir, tmp_path / "setup", "setup", register=False).pull(BBOX)  # creates the tiles offline
    config = tmp_path / "config.yaml"
    config.write_text(f"backend: {backend}\nmodel: stand-in\neffort: low\nasset_cache: {tmp_path / 'assets'}\n"
                      "pricing: {input: 0, output: 0, cache_read: 0}\n")
    stand_in = tmp_path / "bin" / program
    stand_in.parent.mkdir()
    stand_in.write_text(STAND_IN.format(python=sys.executable, session=session, world=world.world_dir, workspaces=tmp_path / "workspaces"))
    stand_in.chmod(0o755)
    env = {**os.environ, "HOME": str(tmp_path), "PATH": f"{stand_in.parent}{os.pathsep}{os.environ['PATH']}"}
    env.pop("CODEX_HOME", None)
    command = [sys.executable, REPO_ROOT / "scripts/run_workflow.py", "--agent_config", config, "--world_dir", world.world_dir,
               "--workspaces_dir", tmp_path / "workspaces", "--poll_seconds", "0.2"]
    killed = subprocess.run([*command, "--task", "Build the station"], env=env, capture_output=True, text=True, timeout=60)
    assert killed.returncode == -signal.SIGKILL and read_chat(world)["crashed"]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

    events = [(e["kind"], e["by"]) for e in world.read_events()[0]]
    assert events[:8] == [("message", "owner"), ("start", "manager"), ("crash", "manager"), ("start", "manager"),
                          ("start", "alice"), ("crash", "alice"), ("start", "alice"), ("push", "alice")]
    assert sorted(events[8:]) == [("approve", "manager"), ("finish", "alice"), ("finish", "manager"), ("merge", "manager")]
    assert world.pull_request(1)["status"] == "merged"
    assert "# platforms" in (world.tile_store.path("9q8yyv4") / "scene.py").read_text()
    assert json.loads(sorted(world.world_dir.glob("transcripts/alice_*.jsonl"))[-1].read_text().splitlines()[-1])["time"]
    sessions = [*tmp_path.glob(".claude/projects/*/*.jsonl"), *tmp_path.glob(".codex/sessions/*/*/*/*.jsonl")]
    assert len(sessions) == 3  # one of the manager, resumed after its crash, and one for each run of alice
    for marker in ("killed_world", "killed_alice"):
        assert not Path("/proc", (tmp_path / marker).read_text()).exists()
