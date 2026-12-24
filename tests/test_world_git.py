"""Test the local wgit flow on a synthetic world, without network access or Blender."""

import json

import pytest
from shapely.geometry import box

from reality_builder.cli import world_api
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.cli.world_git_utils import run_git

BBOX = box(-122.3969, 37.7757, -122.3950, 37.7772)
TILES = ["9q8yyuc", "9q8yyuf", "9q8yyv1", "9q8yyv4"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(world_api, "fetch_osm", offline)
    monkeypatch.setattr(world_api, "build_tile_elevation", lambda *args, **kwargs: None)
    return WorldAPI.create(tmp_path / "world", "test", tmp_path / "tiles", -122.4194, 37.7749)


def workspace(world, tmp_path, name):
    agent = WorldGit.clone(world.world_dir, tmp_path / name, name)
    agent.pull(BBOX)
    return agent


def edit_scene(agent, tile, line):
    path = agent.tile_path(tile) / "scene.py"
    path.write_text(path.read_text() + f"\n# {line}\n")


def test_pull_creates_editable_tiles_and_readonly_ring(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    assert agent.state["editable"] == TILES
    assert len(agent.state["readonly"]) == 12
    readonly_scene = agent.tile_path(agent.state["readonly"][0]) / "scene.py"
    assert readonly_scene.exists() and not readonly_scene.stat().st_mode & 0o200


def test_layers_come_from_tiles_folder(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    assert sorted(p.name for p in world.tile_store.root.iterdir()) == sorted(agent.tiles)
    (world.tile_store.path(TILES[0]) / "map.png").write_bytes(b"layer")
    agent.sync()
    layer = agent.tile_path(TILES[0]) / "map.png"
    assert layer.read_bytes() == b"layer" and not layer.stat().st_mode & 0o200
    assert agent.changed_paths() == []


def test_commit_charges_ledger_to_changed_tiles(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    edit_scene(agent, TILES[0], "first")
    edit_scene(agent, TILES[1], "second")
    agent.log_usage(input_tokens=1001, output_tokens=10, cost_usd=1.0, renders=3)
    assert agent.status()["changed_tiles"] == TILES[:2]
    result = agent.commit("Edit two tiles")
    assert result["tiles"] == TILES[:2]
    stats = [json.loads((agent.tile_path(t) / "metadata.json").read_text())["stats"] for t in TILES[:2]]
    assert [s["input_tokens"] for s in stats] == [501, 500]
    assert sum(s["renders"] for s in stats) == 3 and stats[0]["cost_usd"] == pytest.approx(0.5)
    assert agent.ledger_entries() == []


def test_repair_without_tile_changes_charges_branch_tiles(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    edit_scene(agent, TILES[2], "edit")
    agent.commit("Edit")
    agent.log_usage(output_tokens=40, cost_usd=0.2)
    result = agent.commit("Repair shared tooling", repair=True)
    assert result["tiles"] == [TILES[2]]
    stats = json.loads((agent.tile_path(TILES[2]) / "metadata.json").read_text())["stats"]
    assert stats["repair_attempts"] == 1 and stats["output_tokens"] == 40


def test_commit_refuses_readonly_tiles(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    readonly = agent.state["readonly"][0]
    agent.unlock_readonly()
    edit_scene(agent, readonly, "not mine")
    with pytest.raises(PermissionError):
        agent.commit("Touch a neighbor")


def test_push_review_accept_and_revision(world, tmp_path):
    agent = workspace(world, tmp_path, "alice")
    edit_scene(agent, TILES[3], "v1")
    agent.commit("Edit")
    pull = agent.push()
    assert pull["id"] == 1 and pull["tiles"] == [TILES[3]]
    world.review(1, approve=False, notes="fix it", reviewer="meta")
    edit_scene(agent, TILES[3], "v2")
    agent.commit("Fix")
    pull = agent.push()
    assert pull["id"] == 1 and len(pull["revisions"]) == 2 and pull["status"] == "open"
    world.review(1, approve=True, notes="ok", reviewer="meta")
    assert world.accept(1, reviewer="manager")["status"] == "merged"
    assert "# v2" in (world.tile_store.path(TILES[3]) / "scene.py").read_text()
    # The merge commit contains the branch, so the workspace fast-forwards onto it.
    assert agent.sync() == {"ahead": 0, "behind": 0, "fast_forwarded": True}


def test_pull_requests_merge_one_at_a_time_without_a_rebase(world, tmp_path):
    alice, bob = workspace(world, tmp_path, "alice"), workspace(world, tmp_path, "bob")
    for agent, tile in ((alice, "9q8yyv4"), (bob, "9q8yyv1")):  # neighboring tiles
        edit_scene(agent, tile, agent.state["name"])
        agent.commit("Edit")
        agent.push()
    world.review(1, approve=True, notes="", reviewer="manager")
    world.review(2, approve=True, notes="", reviewer="manager")
    world.accept(1, reviewer="manager")
    # Pull request 2 was approved on a main that did not have pull request 1.
    with pytest.raises(RuntimeError, match="review it again"):
        world.accept(2, reviewer="manager")
    world.review(2, approve=True, notes="", reviewer="manager")
    assert world.accept(2, reviewer="manager")["status"] == "merged"
    for tile, name in (("9q8yyv4", "alice"), ("9q8yyv1", "bob")):
        assert f"# {name}" in (world.tile_store.path(tile) / "scene.py").read_text()
    assert bob.sync()["fast_forwarded"]


def test_conflicting_pull_request_is_rebased_by_its_author(world, tmp_path):
    alice, bob = workspace(world, tmp_path, "alice"), workspace(world, tmp_path, "bob")
    for agent in (alice, bob):
        edit_scene(agent, "9q8yyv4", agent.state["name"])
        agent.commit("Edit")
        agent.push()
    world.review(1, approve=True, notes="", reviewer="manager")
    world.accept(1, reviewer="manager")
    world.review(2, approve=True, notes="", reviewer="manager")
    with pytest.raises(RuntimeError, match="conflicts with main"):
        world.accept(2, reviewer="manager")
    assert run_git(world.repo, "status", "--porcelain") == ""

    scene = "tiles/9q8yyv4/scene.py"
    assert bob.rebase() == {"status": "conflict", "files": [scene]}
    assert bob.rebase(continue_rebase=True) == {"status": "conflict", "files": [scene]}  # still has conflict markers
    kept = [line for line in (bob.workspace / scene).read_text().splitlines() if not line.startswith(("<<<<<<<", "=======", ">>>>>>>"))]
    (bob.workspace / scene).write_text("\n".join(kept) + "\n")
    assert bob.rebase(continue_rebase=True) == {"status": "rebased", "affected": ["9q8yyv4"]}
    assert len(bob.push()["revisions"]) == 2
    world.review(2, approve=True, notes="", reviewer="manager")
    world.accept(2, reviewer="manager")
    merged = (world.tile_store.path("9q8yyv4") / "scene.py").read_text()
    assert "# alice" in merged and "# bob" in merged


def test_merged_branch_cannot_open_a_pull_request_and_unmerged_ones_close(world, tmp_path):
    alice = workspace(world, tmp_path, "alice")
    edit_scene(alice, "9q8yyv4", "alice")
    alice.commit("Edit")
    alice.push()
    world.review(1, approve=True, notes="", reviewer="manager")
    world.accept(1, reviewer="manager")
    # Pushing a merged branch again must not open a duplicate.
    with pytest.raises(RuntimeError, match="already contains"):
        world.open_pull("pr/alice", "Edit", "alice", ["9q8yyv4"])
    edit_scene(alice, "9q8yyv4", "again")
    alice.commit("Edit again")
    assert alice.push()["id"] == 2
    assert world.close(2, "not needed", reviewer="manager")["status"] == "closed"
    with pytest.raises(RuntimeError, match="already closed"):
        world.close(2, "", reviewer="manager")


def test_event_log_is_read_from_a_position_and_survives_a_cut_off_line(world, tmp_path):
    alice = workspace(world, tmp_path, "alice")
    edit_scene(alice, "9q8yyv4", "alice")
    alice.commit("Edit")
    alice.push(title="Station")
    events, position = world.read_events()
    assert [(e["kind"], e["by"], e["pull_id"], e["text"]) for e in events] == [("push", "alice", 1, "Station")]
    assert world.read_events(position) == ([], position)

    with open(world.events_path, "a") as log:
        log.write('{"time": 1, "kind": "appr')  # a process died while writing
    assert world.read_events(position) == ([], position)
    world.review(1, approve=False, notes="fix it", reviewer="manager")
    world.close(1, notes="", reviewer="owner")
    events, end = world.read_events(position)
    assert [(e["kind"], e["by"]) for e in events] == [("request_changes", "manager"), ("close", "owner")]
    assert world.read_events(end) == ([], end)
