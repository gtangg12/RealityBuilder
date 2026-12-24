"""Test agent runs and how crashes are noticed, the manager's chat, the activity feed and cost accounting. No model is called."""

import json
import signal
import subprocess
import sys

import pytest
from shapely.geometry import box

from reality_builder.agent import agent_utils
from reality_builder.agent.agent_utils import (
    DEFAULT_AGENT_CONFIG, agent_run, claude_code_events, claude_code_usage, codex_events, codex_usage, headless_events, is_running,
    latest_codex_transcript, manager_dir, read_chat, read_run, running_workers, send_message, start_worker, stop_run, total_input_tokens,
    usage_cost, world_activity, world_workers,
)
from reality_builder.cli import world_api
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit

PRICING = {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write_5m": 5.0, "cache_write_1h": 8.0}
# A process that runs as the worker alice until it is stopped.
RUNNING_WORKER = """
import sys, time
from pathlib import Path
from reality_builder.agent.agent_utils import agent_run
from reality_builder.cli.world_api import WorldAPI
with agent_run(WorldAPI(sys.argv[1]), Path(sys.argv[2]), "alice", Path("config.yaml"), "claude_code", session_id="session"):
    print("running", flush=True)
    time.sleep(60)
"""


@pytest.fixture
def world(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(world_api, "fetch_osm", offline)
    monkeypatch.setattr(world_api, "build_tile_elevation", lambda *args, **kwargs: None)
    return WorldAPI.create(tmp_path / "world", "test", tmp_path / "tiles", -122.4194, 37.7749)


@pytest.fixture
def alice(world, tmp_path):
    agent = WorldGit.clone(world.world_dir, tmp_path / "alice", "alice")
    agent.pull(box(-122.3969, 37.7757, -122.3950, 37.7772))
    return agent


def run_alice(world, alice):
    process = subprocess.Popen([sys.executable, "-c", RUNNING_WORKER, str(world.world_dir), str(alice.state_dir)],
                               stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert process.stdout.readline() == "running\n"
    return process


def kinds(world):
    return [(e["kind"], e["by"]) for e in world.read_events()[0]]


def test_run_is_recorded_and_logs_how_it_ends(world, alice):
    assert read_run(alice.state_dir) is None and running_workers(world) == []
    with agent_run(world, alice.state_dir, "alice", "config.yaml", "claude_code", session_id="session") as run:
        assert running_workers(world) == ["alice"]
        with agent_run(world, alice.state_dir, "alice", "config.yaml", "claude_code") as second:
            assert second is None
        run["summary"] = "Built the platforms."
    (listed,) = world_workers(world)
    assert listed["run"]["outcome"] == "finish" and not listed["run"]["running"] and "9q8yyv4" in listed["editable"]
    assert world.read_events()[0][-1]["text"] == "Built the platforms."

    with pytest.raises(OSError):
        with agent_run(world, alice.state_dir, "alice", "config.yaml", "claude_code"):
            raise OSError("no such model")
    assert kinds(world) == [("start", "alice"), ("finish", "alice"), ("start", "alice"), ("crash", "alice")]
    assert "no such model" in world.read_events()[0][-1]["text"]


def test_killed_worker_is_reported_as_crashed_once(world, alice):
    (alice.state_dir / "run.log").write_text("[tool] wgit status\n")
    process = run_alice(world, alice)
    assert running_workers(world) == ["alice"] and kinds(world) == [("start", "alice")]
    process.send_signal(signal.SIGKILL)
    process.wait()
    assert not is_running(alice.state_dir) and read_run(alice.state_dir)["outcome"] is None
    assert running_workers(world) == running_workers(world) == []
    assert kinds(world) == [("start", "alice"), ("crash", "alice")]
    assert world.read_events()[0][-1]["text"] == "[tool] wgit status"


def test_crash_that_nobody_noticed_is_logged_by_the_next_run(world, alice):
    process = run_alice(world, alice)
    process.kill()
    process.wait()
    with agent_run(world, alice.state_dir, "alice", "config.yaml", "claude_code"):
        pass
    assert [kind for kind, _ in kinds(world)] == ["start", "crash", "start", "finish"]


def test_stopped_worker_is_not_a_crash(world, alice):
    process = run_alice(world, alice)
    assert stop_run(world, "alice") == {"stopped": process.pid}
    process.wait(timeout=10)
    assert running_workers(world) == [] and stop_run(world, "alice") == {"stopped": None}
    assert kinds(world) == [("start", "alice"), ("stop", "alice")]
    with pytest.raises(ValueError, match="No worker"):
        stop_run(world, "bob")


def test_start_worker_assigns_tiles_and_restarts(world, tmp_path, monkeypatch):
    config = "configs/agent/claude_code_opus_5_6.yaml"
    launched = []
    monkeypatch.setattr(agent_utils, "start_run", lambda directory, arguments: launched.append(arguments) or 123)
    with pytest.raises(ValueError, match="new worker"):
        start_worker(world.world_dir, "bob", config, tmp_path / "bob")
    started = start_worker(world.world_dir, "bob", config, tmp_path / "bob", ["9q8yyv4", "9q8yyv5"])
    assert started["editable"] == ["9q8yyv4", "9q8yyv5"] and started["pid"] == 123
    assert "--headless" in launched[0] and launched[0][launched[0].index("--workspace") + 1] == str(tmp_path / "bob")

    # While bob runs, his tiles are his and he cannot be started twice.
    with agent_run(world, tmp_path / "bob" / ".wgit", "bob", config, "claude_code", session_id="session"):
        with pytest.raises(ValueError, match="editable by a worker"):
            start_worker(world.world_dir, "carol", config, tmp_path / "carol", ["9q8yyv5"])
        with pytest.raises(ValueError, match="already running"):
            start_worker(world.world_dir, "bob", config, task="Rebase")

    # Once he stops, a restart needs only his name.
    start_worker(world.world_dir, "bob", config, task="Rebase and push again")
    assert launched[-1][-1] == "--task=Rebase and push again"
    assert launched[-1][launched[-1].index("--workspace") + 1] == str(tmp_path / "bob")


def test_worker_gets_the_config_of_the_latest_manager(world, tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(agent_utils, "start_run", lambda directory, arguments: launched.append(arguments) or 123)
    start_worker(world.world_dir, "bob", workspace=tmp_path / "bob", tiles=["9q8yyv4"])
    config = tmp_path / "codex.yaml"
    config.touch()
    manager_dir(world.world_dir).mkdir()
    with agent_run(world, manager_dir(world.world_dir), "manager", config, "codex"):
        start_worker(world.world_dir, "bob")
    assert [a[a.index("--agent_config") + 1] for a in launched] == [str(DEFAULT_AGENT_CONFIG), str(config)]


def test_message_waits_in_the_event_log_and_the_chat_shows_the_manager_state(world):
    send_message(world, "Build the station")
    chat = read_chat(world)
    assert [(e["role"], e["text"]) for e in chat["entries"]] == [("user", "Build the station")]
    assert not chat["running"] and not chat["busy"] and not chat["crashed"]
    assert kinds(world) == [("message", "owner")]
    with agent_run(world, agent_utils.manager_dir(world.world_dir), "manager", "config.yaml", "claude_code"):
        assert read_chat(world, since=chat["next"]) == {"entries": [], "next": 1, "running": True, "busy": True, "crashed": False}
    with pytest.raises(ValueError):
        send_message(world, "  ")


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_headless_transcript_gives_tool_calls_messages_and_images(tmp_path):
    render = tmp_path / ".wgit" / "renders" / "view.png"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"png")
    transcript = tmp_path / "transcript.jsonl"
    write_jsonl(transcript, [
        {"time": "2026-12-25T10:00:00+00:00", "role": "assistant", "content": [{"type": "thinking"}, {"type": "text", "text": "Looking."}]},
        {"time": "2026-12-25T10:00:05+00:00", "role": "tool", "name": "wtools", "input": {"args": ["view", "--name", "a b"]},
         "is_error": False, "output": '{"images": [".wgit/renders/view.png", "missing.png"]}'},
    ])
    events = headless_events(transcript, tmp_path)
    assert [e["kind"] for e in events] == ["message", "tool"]
    assert events[1]["text"] == "wtools view --name 'a b'" and events[1]["images"] == [str(render)]
    assert events[1]["time"] - events[0]["time"] == 5


def test_claude_code_transcript_gives_commands_and_text(tmp_path):
    transcript = tmp_path / "session.jsonl"
    write_jsonl(transcript, [
        {"type": "user", "timestamp": "2026-12-25T10:00:00Z", "message": {"content": "task"}},
        {"type": "assistant", "timestamp": "2026-12-25T10:00:01.500Z", "message": {"content": [
            {"type": "text", "text": "Editing."}, {"type": "tool_use", "name": "Edit", "input": {"file_path": "tiles/9q8yyv4/scene.py"}},
            {"type": "tool_use", "name": "Bash", "input": {"command": "wgit commit --message x"}}]}},
    ])
    assert [e["text"] for e in claude_code_events(transcript)] == ["Editing.", "Edit tiles/9q8yyv4/scene.py", "wgit commit --message x"]


def test_codex_transcript_gives_commands_edits_and_text(tmp_path):
    transcript = tmp_path / "transcript.jsonl"
    items = [{"type": "reasoning", "text": "Hm."}, {"type": "agent_message", "text": "Editing."},
             {"type": "command_execution", "command": "/bin/bash -lc 'wgit status'", "aggregated_output": "", "status": "failed"},
             {"type": "file_change", "changes": [{"path": "tiles/9q8yyv4/scene.py", "kind": "update"}], "status": "completed"},
             {"type": "tool_call", "tool": "view_image"}]
    write_jsonl(transcript, [{"time": "2026-12-26T10:00:00+00:00", "type": "thread.started", "thread_id": "abc"},
                             *({"time": "2026-12-26T10:00:01+00:00", "type": "item.completed", "item": item} for item in items)])
    events = codex_events(transcript, tmp_path)
    assert [e["text"] for e in events] == ["Editing.", "wgit status", "Edit tiles/9q8yyv4/scene.py", "view_image"]
    assert [e["error"] for e in events] == [False, True, False, False]


def test_world_activity_merges_workers_and_events(world, alice, tmp_path):
    transcript = alice.state_dir / "agent_transcripts" / "run.jsonl"
    write_jsonl(transcript, [{"time": "2026-12-25T10:00:02+00:00", "role": "tool", "name": "write_file",
                              "input": {"path": "tiles/9q8yyv4/scene.py"}, "is_error": False, "output": "wrote"}])
    with agent_run(world, alice.state_dir, "alice", "config.yaml", "anthropic", transcript):
        scene = alice.tile_path("9q8yyv4") / "scene.py"
        scene.write_text(scene.read_text() + "\n# station\n")
        alice.commit("Station")
        alice.push()
    world.review(1, approve=True, notes="good", reviewer="manager")
    world.accept(1, reviewer="manager")
    entries = world_activity(world)
    assert [(e["agent"], e["text"]) for e in entries] == [
        ("alice", "write_file tiles/9q8yyv4/scene.py"), ("alice", "started a run"), ("alice", "pushed PR #1: Station"),
        ("alice", "finished its run"), ("manager", "approved PR #1: good"), ("manager", "merged PR #1: Station")]
    assert [e["text"] for e in world_activity(world, since=entries[-2]["time"])] == ["merged PR #1: Station"]
    assert {e["agent"] for e in world_activity(world, agent="manager")} == {"manager"}


def test_usage_cost_splits_cache_writes():
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 10000,
             "cache_creation_input_tokens": 3000, "cache_creation": {"ephemeral_1h_input_tokens": 1000}}
    expected = (1000 * 4 + 500 * 20 + 10000 * 0.2 + 2000 * 5 + 1000 * 8) / 1e6
    assert usage_cost(usage, PRICING) == pytest.approx(expected)
    assert total_input_tokens(usage) == 14000


def test_usage_cost_accepts_null_fields():
    usage = {"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": None, "cache_creation_input_tokens": None,
             "cache_creation": None}
    assert usage_cost(usage, PRICING) == pytest.approx(10 * 4 / 1e6)


def test_claude_code_usage_deduplicates_messages(tmp_path):
    usage = {"input_tokens": 100, "output_tokens": 50}
    records = [
        {"type": "user", "timestamp": "2026-12-24T01:00:00Z", "message": {}},
        {"type": "assistant", "timestamp": "2026-12-24T01:00:05Z", "message": {"id": "m1", "usage": usage}},
        {"type": "assistant", "timestamp": "2026-12-24T01:00:06Z", "message": {"id": "m1", "usage": usage}},
        {"type": "assistant", "timestamp": "2026-12-24T01:01:00Z", "message": {"id": "m2", "usage": usage}},
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records))
    totals = claude_code_usage(path, PRICING)
    assert (totals["messages"], totals["input_tokens"], totals["output_tokens"]) == (2, 200, 100)
    assert totals["elapsed_seconds"] == 60.0 and totals["next_line"] == 4
    assert claude_code_usage(path, PRICING, since_line=3)["messages"] == 1


def test_codex_usage_is_the_growth_of_the_session_totals(tmp_path, monkeypatch):
    def count(second, info):
        return {"timestamp": f"2026-12-26T10:00:{second:02}Z", "type": "event_msg", "payload": {"type": "token_count", "info": info}}

    def totals(input_tokens, cached, output):
        return {"total_token_usage": {"input_tokens": input_tokens, "cached_input_tokens": cached, "output_tokens": output}}

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = tmp_path / "sessions/2026/12/26/rollout-2026-12-26T10-00-00-abc.jsonl"
    write_jsonl(path, [{"timestamp": "2026-12-26T10:00:00Z", "type": "session_meta", "payload": {"cwd": "/workspace"}},
                       count(1, None), count(5, totals(1000, 0, 100)), count(20, totals(3000, 1500, 300))])
    usage = codex_usage(path, PRICING)
    assert (usage["input_tokens"], usage["output_tokens"], usage["messages"], usage["elapsed_seconds"]) == (3000, 300, 2, 20.0)
    later = codex_usage(path, PRICING, since_line=3)
    assert (later["input_tokens"], later["output_tokens"], later["messages"], later["next_line"]) == (2000, 200, 1, 4)
    assert later["cost_usd"] == pytest.approx((500 * 4 + 1500 * 0.2 + 200 * 20) / 1e6, abs=1e-4)
    assert latest_codex_transcript("/workspace", 0) == path and latest_codex_transcript("/elsewhere", 0) is None
