"""List, export and render tiles for the browser viewer, and serve what its manager panel shows.

The 3D view reads tiles from a source. A commit source is a snapshot of the accepted world
at one commit of main, or at a pull request revision. The viewer writes the snapshot's
scene.py and metadata.json files from git into the cache once, and links the layer files
from the tiles folder, which never change. A worker source is a worker's workspace,
including edits that are not committed yet, so the page can follow a worker live. A
selection of tiles is loaded in three steps. First, the viewer computes a cache key for each tile from the contents of the
files that its geometry depends on: the tile's own scene.py, map and elevation, the map and
elevation of its eight neighbors, the files in the asset cache, and the
scene-building source code. Second, it builds every tile whose key has no cached export in
one headless Blender job; the neighbors are loaded for their map data but are not built. The
job writes each tile as a .gltf file, a .bin file and images; the viewer renames the images
after their contents, so all tiles share one copy of each texture, and the browser downloads
it once.
Third, it returns the URL of each tile's .gltf file. A render takes the browser's camera,
converts it to the camera convention of render.camera, and renders it with Cycles over the
same tiles.

The browser's three.js scene uses glTF axes, which relate to the local frame like this:

    glTF / three.js        local frame
    x  (east)        ->    x  (east)
    y  (up)          ->    z  (up)
    z  (south)       ->    -y (north)

The panel shows the pull requests and their reviews above the owner's chat with the manager
agent, and lists the workers and their activity. The agents run without the viewer and keep all
of this in files, which the viewer reads (see agent/agent_utils.py). The owner can review and
accept pull requests in the panel and send the manager a message, which starts the manager if
it is not running.

The cache directory is laid out like this:

    <cache_dir>/
        snapshots/<commit>/tiles/   the tiles of the accepted world at a commit
        gltf/<key>.gltf, <key>.bin  one tile's export
        gltf/<key>.json             its build report
        gltf/textures/<hash>.jpg    images, named by the first 16 hex digits of their SHA-256
        jobs/<time>/                Blender job files and logs of exports
        renders/<time>/view.png     rendered views, next to their job files and logs
"""

import functools
import hashlib
import json
import math
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from shapely.geometry import box

from reality_builder.geo import geohash
from reality_builder.geo.frame import LocalFrame
from reality_builder.render.camera import Camera
from reality_builder.render.render import REPO_ROOT, SRC_DIR, Renderer, render_config
from reality_builder.agent.agent_utils import DEFAULT_AGENT_CONFIG, read_chat, send_message, start_manager, stop_run, world_activity, world_workers
from reality_builder.cli.world_git_utils import read_metadata, run_git
from reality_builder.cli.world_api import WorldAPI

MAX_TILES = 64
MAX_RENDER_WIDTH = 1920
# glTF axes (x east, y up, z south) to local axes (x east, y north, z up).
GLTF_TO_LOCAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# A three.js camera looks down its -z axis with +y up; an OpenCV camera looks down +z with +y down.
THREE_TO_OPENCV = np.diag([1.0, -1.0, -1.0])
# Source files that change the built geometry or materials; their contents are part of every cache key.
GEOMETRY_SOURCES = ("scene/*.py", "render/blender/*.py", "geo/*.py", "geo/map/*.py", "geo/elevation/*.py")
IMAGE_SUFFIXES = (".png", ".jpg")


@dataclass
class TileSource:
    """Where the 3D view reads tiles.

    Attributes:
        name: "commit:<sha>" or "worker:<name>".
        root: Directory holding tiles/<geohash>/.
        tiles: Every tile that can be shown, sorted.
        editable: A worker's editable tiles; empty for a commit.
    """

    name: str
    root: Path
    tiles: list[str]
    editable: list[str]

    def path(self, tile: str) -> Path:
        """Directory of a tile."""
        return self.root / "tiles" / tile

    def exists(self, tile: str) -> bool:
        """Whether the source has the tile."""
        return tile in self.tiles


def file_digest(path: Path) -> str:
    """SHA-256 of a file's contents, or "-" if it does not exist."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "-"


def browser_camera(position, quaternion, vertical_fov: float, width: int, height: int, name: str = "view") -> Camera:
    """Convert a three.js perspective camera in glTF axes to a Camera in the local frame.

    Args:
        position: Camera position (x, y, z) in glTF axes.
        quaternion: Camera rotation (x, y, z, w) in glTF axes.
        vertical_fov: Vertical field of view in degrees, as PerspectiveCamera.fov.
        width: Image width in pixels.
        height: Image height in pixels.
        name: Output image stem.

    Returns:
        Camera with an OpenCV pose in local meters and square pixels.
    """
    x, y, z, w = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    pose = np.eye(4)
    pose[:3, :3] = GLTF_TO_LOCAL @ rotation @ THREE_TO_OPENCV
    pose[:3, 3] = GLTF_TO_LOCAL @ np.asarray(position, dtype=np.float64)
    focal = 0.5 * height / math.tan(math.radians(vertical_fov) / 2)
    intrinsics = np.array([[focal, 0.0, 0.5 * width], [0.0, focal, 0.5 * height], [0.0, 0.0, 1.0]])
    return Camera(name, pose, intrinsics, int(width), int(height))


class WorldViewer:
    """Tiles, exports and renders for the browser viewer, and the manager panel's data.

    Attributes:
        api: World API.
        cache_dir: Snapshots, exports, job logs and renders.
        frame: Local frame of the world, which places tile corners in the browser's scene.
        workspaces_dir: Where a manager started here puts new workers' workspaces.
        manager_config: Agent config of a manager started here.
    """

    def __init__(self, world_dir: Path, cache_dir: Path | None = None, workspaces_dir: Path | None = None,
                 manager_config: Path | None = None):
        self.api = WorldAPI(world_dir)
        self.cache_dir = Path(cache_dir or REPO_ROOT / "outputs" / "viewer" / self.api.config["name"]).resolve()
        self.workspaces_dir = workspaces_dir or self.api.world_dir.parent.parent / "workspaces"
        self.manager_config = manager_config or DEFAULT_AGENT_CONFIG
        self.frame = LocalFrame(self.api.config["origin"]["lon"], self.api.config["origin"]["lat"])
        self.blender_lock = threading.Lock()
        sources = sorted(p for pattern in GEOMETRY_SOURCES for p in (SRC_DIR / "reality_builder").glob(pattern))
        self.source_digest = hashlib.sha256("".join(file_digest(p) for p in sources).encode()).hexdigest()

    @functools.cached_property
    def renderer(self) -> Renderer:
        """Renderer with the render config's settings; it starts Blender only when it renders."""
        return Renderer.from_config()

    @property
    def precision(self) -> int:
        """Geohash length of the world's tiles."""
        return self.api.config["geohash_precision"]

    def source(self, spec: dict | None) -> TileSource:
        """The tile source a request names.

        Args:
            spec: {"commit": a commit of the world repository or "main"}, {"worker": a registered
                worker's name}, or None for the latest accepted world.

        Returns:
            The source. A worker's state is reread, since the worker may pull meanwhile.

        Raises:
            ValueError: The commit or worker does not exist.
        """
        spec = spec or {"commit": "main"}
        if "worker" in spec:
            record = next((w for w in self.api.workers() if w["name"] == spec["worker"]), None)
            if record is None:
                raise ValueError(f"No worker named {spec['worker']}")
            workspace = Path(record["workspace"])
            state = json.loads((workspace / ".wgit" / "state.json").read_text())
            tiles = sorted(t for t in state["editable"] + state["readonly"] if (workspace / "tiles" / t / "metadata.json").exists())
            return TileSource(f"worker:{record['name']}", workspace, tiles, state["editable"])
        commit = str(spec["commit"])
        if not re.fullmatch(r"main|[0-9a-f]{7,40}", commit):
            raise ValueError(f"Not a commit: {commit}")
        sha = run_git(self.api.repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
        root = self.cache_dir / "snapshots" / sha
        if not root.exists():
            root.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(dir=root.parent))
            self.api.export_revision(sha, self.api.tiles_at(sha), tmp)
            (tmp / "tiles").mkdir(exist_ok=True)
            try:
                tmp.rename(root)
            except OSError:  # another request wrote the same snapshot first
                shutil.rmtree(tmp)
        return TileSource(f"commit:{sha}", root, sorted(p.name for p in (root / "tiles").iterdir()), [])

    def validate(self, tiles: list[str]) -> list[str]:
        """Check a tile list from the browser and return it without duplicates.

        Raises:
            ValueError: A name is not a geohash of the world's precision, or there are more than MAX_TILES.
        """
        pattern = re.compile(f"[{geohash.BASE32}]{{{self.precision}}}")
        tiles = list(dict.fromkeys(tiles))
        bad = [t for t in tiles if not isinstance(t, str) or not pattern.fullmatch(t)]
        if bad:
            raise ValueError(f"Not tile names: {bad[:5]}")
        if len(tiles) > MAX_TILES:
            raise ValueError(f"{len(tiles)} tiles selected; the viewer loads at most {MAX_TILES}")
        return tiles

    def info(self) -> dict:
        """World summary for the page: name, head commit, center (lon, lat), sun direction and URL of the sky image or None."""
        tiles = self.api.tiles_at("main")
        if tiles:
            bounds = np.array([geohash.bounds(t) for t in tiles])
            center = [float(bounds[:, [0, 2]].mean()), float(bounds[:, [1, 3]].mean())]
        else:
            center = [self.api.config["origin"]["lon"], self.api.config["origin"]["lat"]]
        settings = self.renderer.settings
        return {
            "name": self.api.config["name"],
            "head": run_git(self.api.repo, "rev-parse", "main"),
            "center": center,
            "sun": {"elevation": settings.get("sun_elevation", 48.0), "azimuth": settings.get("sun_azimuth", 215.0)},
            "sky_image": f"/sky/{self.sky_image.name}" if self.sky_image else None,
        }

    @property
    def sky_image(self) -> Path | None:
        """The render config's sky image, if it is downloaded."""
        path = Path(self.renderer.settings.get("sky_image") or "")
        return path if path.is_file() else None

    def tiles_in(self, source: TileSource, bbox: tuple[float, float, float, float]) -> list[dict]:
        """A source's tiles that overlap a WGS84 (west, south, east, north) box.

        Returns:
            One {"geohash", "bounds", "stats", "access"} per tile; access is "editable" or
            "readonly" for a worker and None for a commit.
        """
        west, south, east, north = bbox
        result = []
        for tile in source.tiles:
            w, s, e, n = geohash.bounds(tile)
            if w < east and e > west and s < north and n > south:
                access = None
                if source.name.startswith("worker:"):
                    access = "editable" if tile in source.editable else "readonly"
                stats = read_metadata(source.path(tile)).get("stats", {})
                result.append({"geohash": tile, "bounds": [w, s, e, n], "stats": stats, "access": access})
        return result

    def cover(self, source: TileSource, bbox: tuple[float, float, float, float]) -> list[dict]:
        """Tiles that cover a WGS84 box, or the one tile at a point when the box has no area.

        Returns:
            One {"geohash", "bounds", "exists"} per tile.

        Raises:
            ValueError: The box covers more than MAX_TILES tiles.
        """
        west, south, east, north = bbox
        if west == east and south == north:
            tiles = [geohash.encode(west, south, self.precision)]
        else:
            tiles = geohash.cover(box(west, south, east, north), self.precision)
        self.validate(tiles)
        return [{"geohash": t, "bounds": list(geohash.bounds(t)), "exists": source.exists(t)} for t in tiles]

    def create(self, tiles: list[str]) -> dict:
        """Create missing tiles in the accepted world, downloading their map and elevation data.

        The tiles appear in a new commit of main.

        Returns:
            {"created": geohashes created now}.
        """
        return {"created": self.api.ensure_tiles(self.validate(tiles))}

    def export_key(self, source: TileSource, tile: str, asset_digest: str) -> str:
        """Cache key of a tile's export (see the module docstring)."""
        parts = [self.source_digest, asset_digest, file_digest(source.path(tile) / "scene.py")]
        for name in [tile, *geohash.neighbors(tile)]:
            parts += [file_digest(source.path(name) / "map.npz"), file_digest(source.path(name) / "map_elevation.npz")]
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()

    def asset_digest(self) -> str:
        """SHA-256 over the path, size and modification time of every file in the asset cache."""
        root = Path(render_config().asset_cache).expanduser()
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []
        parts = [f"{p.relative_to(root)}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in files]
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()

    def run_blender(self, source: TileSource, tiles: list[str], output_dir: Path, cameras: list[Camera] = (), export: bool = False,
                    samples: int | None = None) -> dict:
        """Build tiles in one Blender job, loading their existing neighbors as data only.

        Jobs run one at a time, because each one can use the whole GPU.

        Args:
            source: Where the tiles are read.
            tiles: Geohashes to build.
            output_dir: Job directory.
            cameras: Views to render.
            export: Also export each built tile as glTF into output_dir/gltf.
            samples: Cycles samples per pixel; None keeps the render config's value.

        Returns:
            The Renderer.render result.
        """
        context = sorted({n for t in tiles for n in [t, *geohash.neighbors(t)] if source.exists(n)})
        settings = {**self.renderer.settings, **({"samples": samples} if samples else {})}
        renderer = Renderer(self.renderer.blender, settings, self.renderer.timeout_seconds, self.renderer.asset_cache)
        with self.blender_lock:
            return renderer.render([source.path(t) for t in context], list(cameras), output_dir, build_tiles=tiles,
                                   export_dir=output_dir / "gltf" if export else None)

    def store_export(self, exported: Path, key: str) -> None:
        """Move one tile's exported .gltf and .bin into the cache under its key, and its images under their hashes."""
        gltf_dir = self.cache_dir / "gltf"
        (gltf_dir / "textures").mkdir(parents=True, exist_ok=True)
        document = json.loads(exported.read_text())
        for image in document.get("images", []):
            source = exported.parent / image["uri"]
            name = f"{file_digest(source)[:16]}{source.suffix.lower()}"
            if not (gltf_dir / "textures" / name).exists():
                shutil.copyfile(source, gltf_dir / "textures" / name)
            image["uri"] = f"textures/{name}"
        for buffer in document.get("buffers", []):
            shutil.move(exported.parent / buffer["uri"], gltf_dir / f"{key}.bin")
            buffer["uri"] = f"{key}.bin"
        (gltf_dir / f"{key}.gltf").write_text(json.dumps(document))

    def load(self, source: TileSource, tiles: list[str]) -> list[dict]:
        """Export the selected tiles of a source to glTF, building only those without a cached export.

        Returns:
            One entry per requested tile: {"geohash", "bounds", "corners", "exists"}, where
            corners are the tile's corners in local meters, counterclockwise from the
            southwest. An existing tile also has "url" (None if it built no objects)
            and "errors" (the scene.py traceback or None).
        """
        tiles = self.validate(tiles)
        gltf_dir = self.cache_dir / "gltf"
        gltf_dir.mkdir(parents=True, exist_ok=True)
        asset_digest = self.asset_digest()
        keys = {t: self.export_key(source, t, asset_digest) for t in tiles if source.exists(t)}
        to_build = [t for t, key in keys.items() if not (gltf_dir / f"{key}.json").exists()]
        if to_build:
            job_dir = self.cache_dir / "jobs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            report = self.run_blender(source, to_build, job_dir, export=True)["report"]
            for tile in to_build:
                exported = report["exports"].get(tile)
                if exported:
                    self.store_export(Path(exported), keys[tile])
                record = {"gltf": bool(exported), "errors": report["errors"].get(tile)}
                (gltf_dir / f"{keys[tile]}.json").write_text(json.dumps(record, indent=2))
            shutil.rmtree(job_dir / "gltf", ignore_errors=True)
        result = []
        for tile in tiles:
            w, s, e, n = geohash.bounds(tile)
            corners = self.frame.to_local([w, e, e, w], [s, s, n, n]).round(3).tolist()
            entry = {"geohash": tile, "bounds": [w, s, e, n], "corners": corners, "exists": tile in keys}
            if tile in keys:
                record = json.loads((gltf_dir / f"{keys[tile]}.json").read_text())
                entry.update(url=f"/gltf/{keys[tile]}.gltf" if record["gltf"] else None, errors=record["errors"])
            result.append(entry)
        return result

    def render(self, source: TileSource, tiles: list[str], camera: dict, width: int, height: int, samples: int) -> dict:
        """Render the browser's view of the selected tiles with Cycles.

        Args:
            source: Where the tiles are read.
            tiles: Geohashes to build.
            camera: {"position", "quaternion", "fov"} of the three.js camera.
            width: Image width in pixels; capped at MAX_RENDER_WIDTH, keeping the aspect ratio.
            height: Image height in pixels.
            samples: Cycles samples per pixel.

        Returns:
            {"url", "seconds", "errors"}: the image URL, Blender's wall time, and scene.py
            tracebacks by tile.
        """
        tiles = [t for t in self.validate(tiles) if source.exists(t)]
        if not tiles:
            raise ValueError("No loaded tiles to render")
        if width <= 0 or height <= 0:
            raise ValueError(f"Image size must be positive, got {width}x{height}")
        scale = min(1.0, MAX_RENDER_WIDTH / width)
        width, height = int(width * scale), int(height * scale)
        view = browser_camera(camera["position"], camera["quaternion"], float(camera["fov"]), width, height)
        render_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        result = self.run_blender(source, tiles, self.cache_dir / "renders" / render_id, [view], samples=max(1, min(int(samples), 1024)))
        return {"url": f"/renders/{render_id}/view.png", "seconds": result["seconds"], "errors": result["report"]["errors"]}

    def commits(self) -> list[dict]:
        """Accepted commits of main, newest first (see WorldAPI.history)."""
        return self.api.history(limit=200)

    def workers(self) -> list[dict]:
        """Every worker (see agent_utils.world_workers), with the bounds of its editable tiles and when each one's scene.py was last saved."""
        workers = world_workers(self.api)
        for worker in workers:
            scenes = {t: Path(worker["workspace"]) / "tiles" / t / "scene.py" for t in worker["editable"]}
            worker["saved"] = {t: path.stat().st_mtime for t, path in scenes.items() if path.exists()}
            worker["bounds"] = {t: list(geohash.bounds(t)) for t in worker["editable"]}
        return workers

    def activity(self, since: float) -> list[dict]:
        """The world's activity after a time (see agent_utils.world_activity)."""
        return world_activity(self.api, since=since)

    def chat(self, since: int) -> dict:
        """The manager's chat from entry `since` on, and whether the manager runs (see agent_utils.read_chat)."""
        return read_chat(self.api, since)

    def message(self, text: str) -> dict:
        """Send the manager the owner's message, and start the manager if it is not running."""
        send_message(self.api, text)
        start_manager(self.api.world_dir, self.manager_config, self.workspaces_dir)
        return {"sent": True}

    def stop_manager(self) -> dict:
        """Stop the manager; its workers keep running."""
        return stop_run(self.api, "manager")

    def review(self, pull_id: int, approve: bool, notes: str) -> dict:
        """Record the owner's review of a pull request."""
        return self.api.review(pull_id, approve, notes, reviewer="owner")

    def accept(self, pull_id: int) -> dict:
        """Merge an approved pull request (see WorldAPI.accept)."""
        return self.api.accept(pull_id, reviewer="owner")

    def image(self, path: str) -> Path:
        """An image the panel may show: a render in a worker's .wgit folder.

        Raises:
            ValueError: The path is anywhere else, or not a PNG or JPEG file.
        """
        resolved = Path(path).resolve()
        roots = [Path(w["workspace"]) / ".wgit" for w in self.api.workers()]
        if resolved.suffix.lower() not in IMAGE_SUFFIXES or not any(root.resolve() in resolved.parents for root in roots):
            raise ValueError(f"Not an image the viewer serves: {path}")
        return resolved
