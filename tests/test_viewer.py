"""Test the browser viewer's camera conversion, tile sources, export cache and panel images on a synthetic world, without network access or Blender."""

import json
import math

import numpy as np
import pytest
from shapely.geometry import box

from reality_builder.viewer.viewer import WorldViewer, browser_camera
from reality_builder.cli import world_api
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.cli.world_git_utils import run_git

BBOX = (-122.3969, 37.7757, -122.3950, 37.7772)
TILES = ["9q8yyuc", "9q8yyuf", "9q8yyv1", "9q8yyv4"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setenv("REALITY_BUILDER_ASSET_CACHE", str(tmp_path / "assets"))
    monkeypatch.setattr(world_api, "fetch_osm", offline)
    monkeypatch.setattr(world_api, "build_tile_elevation", lambda *args, **kwargs: None)
    return WorldAPI.create(tmp_path / "world", "test", tmp_path / "tiles", -122.4194, 37.7749)


def test_browser_camera_looking_down_has_north_up():
    half = math.sqrt(0.5)
    camera = browser_camera([10.0, 50.0, -20.0], [-half, 0.0, 0.0, half], 60.0, 800, 600)
    np.testing.assert_allclose(camera.pose[:3, 3], [10.0, 20.0, 50.0])
    np.testing.assert_allclose(camera.pose[:3, :3], [[1, 0, 0], [0, -1, 0], [0, 0, -1]], atol=1e-12)


def test_browser_camera_projects_like_three():
    camera = browser_camera([0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0], 60.0, 800, 600)
    points = np.array([[0.0, 10.0, 2.0, 1.0], [0.0, 10.0, 2.0 + 10.0 * math.tan(math.radians(30.0)), 1.0]])
    pixels = camera.intrinsics @ (np.linalg.inv(camera.pose) @ points.T)[:3]
    np.testing.assert_allclose((pixels[:2] / pixels[2]).T, [[400.0, 300.0], [400.0, 0.0]], atol=1e-9)


def test_cover_create_and_list_tiles(world, tmp_path):
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    cells = viewer.cover(viewer.source(None), BBOX)
    assert [c["geohash"] for c in cells] == TILES and not any(c["exists"] for c in cells)
    assert viewer.create(TILES)["created"] == TILES
    latest = viewer.source(None)
    assert [t["geohash"] for t in viewer.tiles_in(latest, BBOX)] == TILES
    assert viewer.cover(latest, (-122.3955, 37.7770, -122.3955, 37.7770)) == [
        {"geohash": "9q8yyv4", "bounds": list(viewer.cover(latest, BBOX)[3]["bounds"]), "exists": True}]
    with pytest.raises(ValueError):
        viewer.cover(latest, (-122.5, 37.7, -122.3, 37.8))
    with pytest.raises(ValueError):
        viewer.validate(["9q8yyv4", "not a tile"])


def test_load_gives_tile_corners_shared_by_neighbors(world, tmp_path):
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    entries = viewer.load(viewer.source(None), TILES)
    corners = np.array([e["corners"] for e in entries])
    w, s, e, n = entries[0]["bounds"]
    np.testing.assert_allclose(corners[0], viewer.frame.to_local([w, e, e, w], [s, s, n, n]), atol=1e-3)
    # The four tiles form a 2 x 2 block whose shared corners are identical points.
    assert len({tuple(c) for c in corners.reshape(-1, 2)}) == 9


def test_commit_source_is_a_snapshot_of_that_commit(world, tmp_path):
    world.ensure_tiles(TILES[:2])
    first = run_git(world.repo, "rev-parse", "main")
    world.ensure_tiles(TILES)
    (world.tile_store.path(TILES[0]) / "map.png").write_bytes(b"preview")
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    old, latest = viewer.source({"commit": first}), viewer.source({"commit": "main"})
    assert old.tiles == TILES[:2] and latest.tiles == TILES
    assert (old.path(TILES[0]) / "map.png").is_symlink() and (old.path(TILES[0]) / "map.png").read_bytes() == b"preview"
    assert (old.path(TILES[0]) / "scene.py").read_text() == (world.tile_store.path(TILES[0]) / "scene.py").read_text()
    with pytest.raises(ValueError):
        viewer.source({"commit": "main; rm -rf /"})
    with pytest.raises(ValueError):
        viewer.source({"worker": "nobody"})


def test_worker_source_follows_uncommitted_edits(world, tmp_path):
    worker = WorldGit.clone(world.world_dir, tmp_path / "alice", "alice")
    worker.pull(box(*BBOX))
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    source = viewer.source({"worker": "alice"})
    access = {t["geohash"]: t["access"] for t in viewer.tiles_in(source, (-122.40, 37.774, -122.393, 37.779))}
    assert [t for t, a in access.items() if a == "editable"] == TILES
    assert set(access.values()) == {"editable", "readonly"}
    digest = viewer.asset_digest()
    before = viewer.export_key(source, "9q8yyv4", digest)
    assert viewer.export_key(source, "9q8yyv4", digest) == before
    scene = source.path("9q8yyv4") / "scene.py"
    scene.write_text(scene.read_text() + "\n# edit\n")
    assert viewer.export_key(source, "9q8yyv4", digest) != before
    assert viewer.workers()[0]["saved"]["9q8yyv4"] == scene.stat().st_mtime
    (tmp_path / "assets" / "ambientcg" / "Bricks001").mkdir(parents=True)
    (tmp_path / "assets" / "ambientcg" / "Bricks001" / "color.jpg").write_bytes(b"texture")
    assert viewer.asset_digest() != digest


def test_panel_images_come_only_from_renders(world, tmp_path):
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    render = WorldGit.clone(world.world_dir, tmp_path / "alice", "alice").state_dir / "renders" / "view.png"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"png")
    assert viewer.image(str(render)) == render.resolve()
    for path in (world.repo / "world.yaml", world.pull_requests_dir / "1" / "pull.json", tmp_path / "elsewhere.png"):
        with pytest.raises(ValueError):
            viewer.image(str(path))


def test_store_export_shares_textures_by_content(world, tmp_path):
    viewer = WorldViewer(world.world_dir, cache_dir=tmp_path / "cache")
    for tile, key in (("a", "1" * 64), ("b", "2" * 64)):
        export = tmp_path / "export" / tile
        (export / "textures").mkdir(parents=True)
        (export / "textures" / "color.jpg").write_bytes(b"same image")
        (export / f"{tile}.bin").write_bytes(tile.encode())
        document = {"images": [{"uri": "textures/color.jpg"}], "buffers": [{"uri": f"{tile}.bin", "byteLength": 1}]}
        (export / f"{tile}.gltf").write_text(json.dumps(document))
        viewer.store_export(export / f"{tile}.gltf", key)
    gltf_dir = tmp_path / "cache" / "gltf"
    first, second = (json.loads((gltf_dir / f"{key}.gltf").read_text()) for key in ("1" * 64, "2" * 64))
    assert first["images"] == second["images"] and len(list((gltf_dir / "textures").iterdir())) == 1
    assert (gltf_dir / first["images"][0]["uri"]).read_bytes() == b"same image"
    assert second["buffers"][0]["uri"] == f"{'2' * 64}.bin" and (gltf_dir / f"{'2' * 64}.bin").read_bytes() == b"b"
