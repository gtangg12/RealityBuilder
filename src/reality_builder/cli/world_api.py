r"""Provide the world API, which is the hosted side of wgit.

A world has a world directory and a tiles folder. The tiles folder is given to
`wgit init` and holds one complete directory for every accepted tile (see world_git_utils).
The world directory holds the rest:

    repo/           the accepted world (git, branch `main`): world.yaml and tiles/<geohash>/
                    with each tile's metadata.json and scene.py
    cache/          OpenStreetMap responses, 3DEP elevation chunks, imagery and the crossing registry
    pull_requests/  <id>/pull.json for every pull request: its revisions and reviews
    events.jsonl    one line for everything that happens in the world, in order
    workers/        <name>.json for every workspace cloned from the world: its path and branch
    manager/        the manager agent's checkout, chat and token usage (agent/agent.py)

Workers never write to `repo/` directly. Instead, each worker pushes a `pr/<name>` branch and
opens a pull request. When a reviewer accepts it, every affected tile is merged in one
commit, so neighboring edits are published together. Pull requests merge one at a time, and
each is reviewed on the current main: an approval no longer counts once another pull request
merges. The author has to rebase only when the pull request's diff conflicts with main.

A pull request moves through these states, which are stored in pull.json:

    push ──> open ──review --approve──> approved ──accept──> merged
               ^  \
               |   review --request_changes
               |    \
               +──── changes_requested   (the author's next push adds a revision)

An unmerged pull request can also be closed without merging, for example a duplicate.

Whoever changes the world through this class also adds a line to events.jsonl, such as

    {"time": 1798261420.5, "kind": "approve", "by": "manager", "pull_id": 5, "text": "Tracks match the aerial"}

The kinds are push, approve, request_changes, merge and close, and the agents add start,
finish, stop and crash for their runs and message for what the owner tells the manager
(agent/agent_utils.py). A reader remembers the position up to which it has read, so looking for
news costs the same however long the log is.
"""

import fcntl
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from reality_builder.geo import geohash
from reality_builder.geo.frame import LocalFrame
from reality_builder.geo.map.map_data import MapData
from reality_builder.geo.map.osm import fetch_osm
from reality_builder.geo.map.tile_map import CrossingRegistry, build_tile_maps, map_stats, write_map_preview
from reality_builder.geo.elevation.tile_grid import build_tile_elevation, write_elevation_preview
from reality_builder.cli.world_git_utils import (
    DEFAULT_SCENE, LAYER_FILES, STAT_FIELDS, GitError, TileStore, changed_tiles, is_ancestor, run_git, tile_dir,
    write_json, write_metadata,
)

# Extra OSM download around new tiles (about 45 m east-west, 55 m north-south in SF) so features crossing the edge are complete.
OSM_MARGIN_DEGREES = 0.0005
GITATTRIBUTES = "*.npz binary\n*.png binary\n*.jpg binary\n*.glb binary\n*.blend binary\n"
# Layer files live in the tiles folder, so the repository and its workspaces ignore them.
GITIGNORE = "__pycache__/\n" + "".join(f"tiles/*/{name}\n" for name in LAYER_FILES)


def utc_now() -> str:
    """Current UTC time as an ISO 8601 string with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorldAPI:
    """Server-side operations on a world directory.

    Attributes:
        world_dir: World directory (see the module docstring for its layout).
        repo: Accepted world repository.
        tile_store: Tiles folder with every accepted tile, complete.
        cache: Downloaded source data shared by every tile.
        pull_requests_dir: Pull request records.
        events_path: The event log.
        workers_dir: One record per workspace cloned from the world.
        config: Parsed world.yaml.
        frame: Local frame at the world's origin, shared by every tile.
    """

    def __init__(self, world_dir: Path):
        self.world_dir = Path(world_dir).resolve()
        self.repo = self.world_dir / "repo"
        self.cache = self.world_dir / "cache"
        self.pull_requests_dir = self.world_dir / "pull_requests"
        self.events_path = self.world_dir / "events.jsonl"
        self.workers_dir = self.world_dir / "workers"
        self.config = yaml.safe_load((self.repo / "world.yaml").read_text())
        self.tile_store = TileStore(self.config["tiles_dir"])
        self.frame = LocalFrame(self.config["origin"]["lon"], self.config["origin"]["lat"])

    @property
    def url(self) -> str:
        """Git URL that workspaces clone from and push to."""
        return f"file://{self.repo}"

    @classmethod
    def create(
        cls,
        world_dir: Path,
        name: str,
        tiles_dir: Path,
        origin_lon: float,
        origin_lat: float,
        elevation_cell_size: float = 2.0,
    ) -> "WorldAPI":
        """Initialize an empty world whose tiles share one regional origin.

        Tiles are not created here; they appear on demand when a workspace pulls them.

        Args:
            world_dir: New world directory.
            name: World name, e.g. "sf".
            tiles_dir: Tiles folder; it may be outside the world directory.
            origin_lon: Longitude of the local frame origin in degrees.
            origin_lat: Latitude of the local frame origin in degrees.
            elevation_cell_size: Spacing of the shared elevation lattice in meters.

        Returns:
            API for the new world.

        Raises:
            FileExistsError: A world already exists there.
        """
        world_dir = Path(world_dir).resolve()
        repo = world_dir / "repo"
        if (repo / "world.yaml").exists():
            raise FileExistsError(f"World already exists at {world_dir}")
        (repo / "tiles").mkdir(parents=True)
        store = TileStore(tiles_dir)
        store.root.mkdir(parents=True, exist_ok=True)
        config = {
            "name": name,
            "tiles_dir": str(store.root),
            "origin": {"lon": origin_lon, "lat": origin_lat},
            "geohash_precision": geohash.PRECISION,
            "elevation_cell_size": elevation_cell_size,
            "frame": "x east, y north (PROJ topocentric at origin), z up (DEM height), meters",
        }
        (repo / "world.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (repo / ".gitattributes").write_text(GITATTRIBUTES)
        (repo / ".gitignore").write_text(GITIGNORE)
        (repo / "README.md").write_text(
            f"# World: {name}\n\nManaged by wgit. Clone with `wgit clone`, then `wgit pull --bbox ...`.\n"
        )
        (repo / "tiles" / ".gitkeep").write_text("")
        run_git(repo, "init", "--initial-branch=main")
        run_git(repo, "config", "user.name", "world-api")
        run_git(repo, "config", "user.email", "world-api@localhost")
        run_git(repo, "config", "uploadpack.allowFilter", "true")
        run_git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-m", f"Initialize world {name}")
        for directory in ("cache", "pull_requests"):
            (world_dir / directory).mkdir(exist_ok=True)
        return cls(world_dir)

    @contextmanager
    def lock(self):
        """Context manager holding an exclusive file lock, so writes from concurrent agents run one at a time."""
        with open(self.world_dir / ".lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def ensure_tiles(self, tiles: list[str]) -> list[str]:
        """Create any missing tiles with their map and elevation layers.

        All missing tiles share one OSM download, and road crossings go through the
        world's crossing registry, so a tile created now meets tiles created earlier at
        exactly the same boundary points. If OSM is unreachable the tiles are still
        created, without map.npz.

        Args:
            tiles: Geohashes that must exist.

        Returns:
            Geohashes of the tiles created by this call, committed to main as one commit.
        """
        with self.lock():
            missing = sorted(t for t in set(tiles) if not (tile_dir(self.repo, t) / "metadata.json").exists())
            if not missing:
                return []
            bounds = np.array([geohash.bounds(t) for t in missing])
            region = (
                bounds[:, 0].min() - OSM_MARGIN_DEGREES,
                bounds[:, 1].min() - OSM_MARGIN_DEGREES,
                bounds[:, 2].max() + OSM_MARGIN_DEGREES,
                bounds[:, 3].max() + OSM_MARGIN_DEGREES,
            )
            try:
                osm = fetch_osm(region, self.cache / "osm")
                registry = CrossingRegistry(self.cache / "crossings.json")
                maps = build_tile_maps(osm, missing, self.frame, registry)
                registry.save()
            except RuntimeError as error:
                print(f"Road map unavailable: {error}", file=sys.stderr)
                maps = {}
            for tile in missing:
                self._write_tile(tile, maps.get(tile))
            run_git(self.repo, "add", "tiles")
            run_git(self.repo, "commit", "-m", f"api: add tiles {', '.join(missing)}")
            return missing

    def _write_tile(self, tile: str, map_arrays: dict | None) -> None:
        """Write a new tile into the tiles folder and the repository.

        The layer files go only to the tiles folder; metadata.json and the default scene.py go to both.
        """
        path = self.tile_store.path(tile)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "geohash": tile,
            "bounds": list(geohash.bounds(tile)),
            "origin": dict(self.config["origin"]),
            "map_available": map_arrays is not None,
            "elevation_available": False,
            "layers": {},
            "stats": dict(STAT_FIELDS),
        }
        if map_arrays is not None:
            np.savez_compressed(path / "map.npz", **map_arrays)
            write_map_preview(MapData.load(path / "map.npz"), path / "map.png")
            metadata["map_stats"] = map_stats(map_arrays)
            metadata["layers"]["map"] = {"source": "OpenStreetMap contributors (ODbL)", "fetched": utc_now()}
        grid = build_tile_elevation(tile, self.frame, self.config["elevation_cell_size"], self.cache / "dem")
        if grid is not None:
            grid.save(path / "map_elevation.npz")
            west, south, east, north = geohash.bounds(tile)
            corners = self.frame.to_local(np.array([west, east, east, west]), np.array([south, south, north, north]))
            write_elevation_preview(grid, corners, path / "map_elevation.png", tile)
            metadata["elevation_available"] = True
            metadata["layers"]["elevation"] = {
                "source": "USGS 3DEP (best available bare-earth DEM)",
                "cell_size": grid.cell_size,
                "known_fraction": round(float(np.isfinite(grid.heights).mean()), 4),
                "fetched": utc_now(),
            }
        repo_path = tile_dir(self.repo, tile)
        repo_path.mkdir(parents=True, exist_ok=True)
        write_metadata(repo_path, metadata)
        (repo_path / "scene.py").write_text(DEFAULT_SCENE.format(geohash=tile))
        self.tile_store.publish(tile, repo_path)

    def pull_requests(self) -> list[dict]:
        """Every pull request record, by ID."""
        return [json.loads(p.read_text()) for p in sorted(self.pull_requests_dir.glob("*/pull.json"), key=lambda p: int(p.parent.name))]

    def pull_request(self, pull_id: int) -> dict:
        """One pull request record (pull.json)."""
        return json.loads((self.pull_requests_dir / str(pull_id) / "pull.json").read_text())

    def _save_pull(self, pull: dict, kind: str, by: str, text: str) -> None:
        """Log what happened to a pull request and write its record to pull_requests/<id>/pull.json.

        The event goes first, so a crash in between can repeat an event but never lose one.
        """
        self.append_event(kind, by, text, pull["id"])
        path = self.pull_requests_dir / str(pull["id"])
        path.mkdir(parents=True, exist_ok=True)
        write_json(path / "pull.json", pull)

    def log_event(self, kind: str, by: str, text: str = "") -> None:
        """Add an event that concerns no pull request, such as a worker's run ending, to the event log."""
        with self.lock():
            self.append_event(kind, by, text)

    def append_event(self, kind: str, by: str, text: str, pull_id: int | None = None) -> None:
        """Add one line to the event log; the caller holds the lock."""
        event = {"time": round(time.time(), 3), "kind": kind, "by": by, **({"pull_id": pull_id} if pull_id else {}), "text": text}
        with open(self.events_path, "ab+") as log:
            if log.tell():
                log.seek(-1, os.SEEK_END)
                if log.read(1) != b"\n":  # a crash cut the last line off
                    log.write(b"\n")
            log.write(json.dumps(event).encode() + b"\n")

    def read_events(self, position: int = 0) -> tuple[list[dict], int]:
        """Events added to the log after a position.

        Args:
            position: Byte offset returned by an earlier call; 0 reads the whole log.

        Returns:
            The events, oldest first, and the position after the last of them. A line that a
            crash cut off is skipped.
        """
        if not self.events_path.exists():
            return [], position
        with open(self.events_path, "rb") as log:
            log.seek(position)
            data = log.read()
        lines = data[: data.rfind(b"\n") + 1]
        events = []
        for line in lines.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        return events, position + len(lines)

    def open_pull(self, branch: str, title: str, author: str, tiles: list[str]) -> dict:
        """Open a pull request for a pushed branch, or add a revision to its open pull request.

        A branch has at most one unmerged pull request; pushing again after review
        (approved or changes requested) appends a revision and reopens it.

        Args:
            branch: Pushed branch, `pr/<agent name>`.
            title: Pull request title (kept from the first revision).
            author: Agent name.
            tiles: Tiles changed by the branch.

        Returns:
            The pull request record: id, branch, title, author, status, tiles,
            revisions (commit, time) and reviews.

        Raises:
            RuntimeError: Main already contains the branch, as when it is pushed again
                after its merge.
        """
        with self.lock():
            commit = run_git(self.repo, "rev-parse", f"refs/heads/{branch}")
            if is_ancestor(self.repo, commit, "main"):
                raise RuntimeError(f"Main already contains {branch} at {commit[:7]}; commit new changes before pushing")
            pull = next((p for p in self.pull_requests() if p["branch"] == branch and p["status"] in ("open", "approved", "changes_requested")), None)
            if pull is None:
                pull = {
                    "id": max([p["id"] for p in self.pull_requests()], default=0) + 1,
                    "branch": branch,
                    "title": title,
                    "author": author,
                    "status": "open",
                    "created": utc_now(),
                    "revisions": [],
                    "reviews": [],
                }
            pull["status"] = "open"
            pull["tiles"] = tiles
            pull["revisions"].append({"commit": commit, "time": utc_now()})
            number = len(pull["revisions"])
            self._save_pull(pull, "push", author, pull["title"] if number == 1 else f"revision {number} of {pull['title']}")
            return pull

    def pull_diff(self, pull_id: int) -> str:
        """Diff of a pull request: its latest revision against the merge base with main, or its merge commit once merged."""
        pull = self.pull_request(pull_id)
        if pull.get("merge_commit"):
            return run_git(self.repo, "diff", f"{pull['merge_commit']}^1", pull["merge_commit"])
        return run_git(self.repo, "diff", f"main...{pull['revisions'][-1]['commit']}")

    def latest_merge(self) -> str:
        """Merge commit of the pull request merged last, or "" before the first merge."""
        return run_git(self.repo, "rev-list", "--merges", "-1", "main")

    def review(self, pull_id: int, approve: bool, notes: str, reviewer: str) -> dict:
        """Record a review of a pull request's latest revision.

        Args:
            pull_id: Pull request ID.
            approve: True approves; False requests changes.
            notes: Reviewer findings, shown to the author.
            reviewer: Name of the reviewer, such as "manager" or "owner".

        Returns:
            The updated pull request record.
        """
        with self.lock():
            pull = self.pull_request(pull_id)
            pull["reviews"].append(
                {"reviewer": reviewer, "approve": approve, "notes": notes, "time": utc_now(),
                 "commit": pull["revisions"][-1]["commit"], "latest_merge": self.latest_merge()}
            )
            pull["status"] = "approved" if approve else "changes_requested"
            self._save_pull(pull, "approve" if approve else "request_changes", reviewer, notes)
            return pull

    def accept(self, pull_id: int, reviewer: str) -> dict:
        """Merge an approved pull request so all its tiles publish together.

        After the merge, the merged metadata.json and scene.py of every tile in the pull
        request are copied into the tiles folder.

        Args:
            pull_id: Pull request ID.
            reviewer: Name of whoever accepts it.

        Returns:
            The updated pull request record with merge_commit and merged time.

        Raises:
            RuntimeError: The pull request is not approved, its branch moved after the
                reviewed revision, another pull request merged after the approval, or its
                diff conflicts with main (the author must rebase and push again).
        """
        with self.lock():
            pull = self.pull_request(pull_id)
            if pull["status"] != "approved":
                raise RuntimeError(f"Pull #{pull_id} is {pull['status']}, not approved")
            head = run_git(self.repo, "rev-parse", f"refs/heads/{pull['branch']}")
            if head != pull["revisions"][-1]["commit"]:
                raise RuntimeError(f"Pull #{pull_id} branch moved since its last reviewed revision")
            if pull["reviews"][-1]["latest_merge"] != self.latest_merge():
                raise RuntimeError(f"Another pull request merged since pull #{pull_id} was approved; review it again on the current main")
            try:
                run_git(self.repo, "merge", "--no-ff", "-m", f"Merge pull #{pull_id}: {pull['title']}", head)
            except GitError as error:
                run_git(self.repo, "merge", "--abort", check=False)
                raise RuntimeError(f"Pull #{pull_id} conflicts with main; its author must run `wgit rebase` and push again") from error
            for tile in pull["tiles"]:
                self.tile_store.publish(tile, tile_dir(self.repo, tile))
            pull["status"] = "merged"
            pull["merge_commit"] = run_git(self.repo, "rev-parse", "HEAD")
            pull["merged"] = utc_now()
            self._save_pull(pull, "merge", reviewer, pull["title"])
            return pull

    def close(self, pull_id: int, notes: str, reviewer: str) -> dict:
        """Close an unmerged pull request without merging it, such as a duplicate.

        Raises:
            RuntimeError: The pull request is already merged or closed.
        """
        with self.lock():
            pull = self.pull_request(pull_id)
            if pull["status"] in ("merged", "closed"):
                raise RuntimeError(f"Pull #{pull_id} is already {pull['status']}")
            pull["status"] = "closed"
            pull["closed"] = {"by": reviewer, "notes": notes, "time": utc_now()}
            self._save_pull(pull, "close", reviewer, notes)
            return pull

    def history(self, tiles: list[str] | None = None, limit: int = 100) -> list[dict]:
        """Accepted commits on main, newest first, optionally limited to those touching some tiles.

        Merges are listed once with every tile their pull request changed
        (`--first-parent -m`), so there is one entry per accepted pull request.

        Args:
            tiles: Only commits touching these geohashes; None for all tiles.
            limit: Maximum number of commits to read.

        Returns:
            One record per commit: commit, author, date, subject, touched tiles and
            their WGS84 bbox [west, south, east, north].
        """
        paths = [f"tiles/{t}" for t in tiles] if tiles else ["tiles"]
        log = run_git(
            self.repo, "log", "main", f"-n{limit}", "--first-parent", "-m", "--name-only",
            "--format=%x00%H%x1f%an%x1f%aI%x1f%s", "--", *paths,
        )
        commits = []
        for record in log.split("\x00")[1:]:
            header, *files = record.strip().split("\n")
            sha, author, date, subject = header.split("\x1f")
            touched = changed_tiles([f for f in files if f])
            if tiles:
                touched = [t for t in touched if t in tiles]
            if not touched:
                continue
            bounds = np.array([geohash.bounds(t) for t in touched])
            commits.append(
                {
                    "commit": sha, "author": author, "date": date, "subject": subject, "tiles": touched,
                    "bbox": [bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max()],
                }
            )
        return commits

    def register_worker(self, name: str, workspace: Path, branch: str) -> None:
        """Record a worker's workspace cloned from the world, so the viewer and the manager agent can find it."""
        self.workers_dir.mkdir(exist_ok=True)
        record = {"name": name, "workspace": str(Path(workspace).resolve()), "branch": branch}
        path = self.workers_dir / f"{name}.json"
        if not path.exists() or json.loads(path.read_text()) != record:
            write_json(path, record)

    def workers(self) -> list[dict]:
        """Every registered workspace whose directory still exists: {"name", "workspace", "branch"}, by name."""
        records = [json.loads(p.read_text()) for p in sorted(self.workers_dir.glob("*.json"))]
        return [r for r in records if Path(r["workspace"]).is_dir()]

    def tiles_at(self, revision: str) -> list[str]:
        """Geohashes of the tiles in the repository at a revision, sorted."""
        listing = run_git(self.repo, "ls-tree", "-d", "--name-only", f"{revision}:tiles", check=False)
        return sorted(t for t in listing.splitlines() if t)

    def export_revision(self, revision: str, tiles: list[str], destination: Path) -> None:
        """Write tiles as they were at a revision.

        Git supplies metadata.json and scene.py at the revision; the layer files, which
        never change, are symlinks into the tiles folder.

        Args:
            revision: Any revision of the world repository, e.g. "main" or a commit.
            tiles: Geohashes to export; tiles missing at that revision are skipped.
            destination: Directory that receives `tiles/<geohash>/`.
        """
        existing = sorted(set(tiles) & set(self.tiles_at(revision)))
        if existing:
            archive = subprocess.run(
                ["git", "archive", revision, *[f"tiles/{t}" for t in existing]], cwd=self.repo, capture_output=True, check=True
            ).stdout
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(destination)
            for tile in existing:
                self.tile_store.fetch_layers(tile, Path(destination) / "tiles" / tile, link=True)
