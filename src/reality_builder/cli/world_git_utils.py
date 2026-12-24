"""Define a tile's files, keep the world's tiles folder, and run git for the other wgit files.

A tile is one geohash cell. Its directory has the same layout in the tiles folder, in the
world repository and in every agent workspace:

    tiles/<geohash>/
        metadata.json        bounds, origin, layer provenance and cost totals
        scene.py             build(tile), the agent's reconstruction code
        map.npz, map.png     OpenStreetMap roads, curbs, buildings and points (map_data.MapData)
        map_elevation.npz    terrain heights (geo.elevation.grid.ElevationGrid)
        map_elevation.png    terrain preview

The first two files are repository files. They record the agents' work and are small, so git
versions them in the world repository. The other four are layer files. They are built from
public data when the tile is created, are large and never change, so git ignores them, and
workspaces copy them from the tiles folder.

The tiles folder is the directory given to `wgit init --tiles_dir`. It holds one complete
directory for every accepted tile. The world API writes both groups of files there when it
creates a tile, and copies the merged repository files there when a pull request is
accepted, so the folder always holds the accepted world.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

# Per-tile cost counters in metadata.json; the default's type decides integer or float accumulation.
STAT_FIELDS = {
    "edits": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "renders": 0,
    "repair_attempts": 0,
    "elapsed_seconds": 0.0,
    "cost_usd": 0.0,
}
REPOSITORY_FILES = ("metadata.json", "scene.py")
LAYER_FILES = ("map.npz", "map.png", "map_elevation.npz", "map_elevation.png")

DEFAULT_SCENE = '''"""Scene code for tile {geohash}.

Local meters: x east, y north, z up. `tile` is a reality_builder.scene.scene.SceneContext.
"""


def build(tile):
    tile.build_terrain()
'''


def tile_dir(root: Path, geohash: str) -> Path:
    """Directory of a tile under a world repo or workspace root."""
    return root / "tiles" / geohash


def read_metadata(path: Path) -> dict:
    """Load `metadata.json` from a tile directory."""
    return json.loads((path / "metadata.json").read_text())


def write_metadata(path: Path, metadata: dict) -> None:
    """Write `metadata.json` with sorted keys so diffs between commits stay small."""
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def add_stats(metadata: dict, stats: dict) -> dict:
    """Add one commit's share of costs to a tile's running totals.

    Only the `stats` block changes; layer flags and provenance written by the world
    API are left as they are.

    Args:
        metadata: Parsed `metadata.json`, updated in place.
        stats: Increments keyed by STAT_FIELDS names; missing keys count as zero.

    Returns:
        The updated metadata.
    """
    totals = metadata.setdefault("stats", dict(STAT_FIELDS))
    for key, default in STAT_FIELDS.items():
        value = totals.get(key, default) + stats.get(key, 0)
        totals[key] = round(value, 6) if isinstance(default, float) else int(value)
    return metadata


def split_stats(stats: dict, count: int) -> list[dict]:
    """Split session costs evenly across the tiles one commit touches.

    Floats divide exactly; integers divide with the remainder going one each to the
    first tiles, so the shares always sum to the original total. Example with 7
    renders over 3 tiles: [3, 2, 2].

    Args:
        stats: Session totals keyed by STAT_FIELDS names.
        count: Number of tiles in the commit.

    Returns:
        One stats dict per tile, in the order the tiles were given.
    """
    shares = [{} for _ in range(count)]
    for key, default in STAT_FIELDS.items():
        value = stats.get(key, 0)
        for k, share in enumerate(shares):
            if isinstance(default, float):
                share[key] = value / count
            else:
                share[key] = int(value) // count + (1 if k < int(value) % count else 0)
    return shares


class TileStore:
    """The tiles folder of a world, a local directory.

    Every file access goes through these methods, so an object store such as S3 can be added later.

    Attributes:
        root: Directory that holds `<geohash>/` for every tile.
    """

    def __init__(self, root: str | Path):
        if str(root).startswith("s3://"):
            raise NotImplementedError(f"Tile stores on S3 are not supported yet ({root}); use a local directory")
        self.root = Path(root).expanduser().resolve()

    def path(self, tile: str) -> Path:
        """Directory of a tile in the tiles folder."""
        return self.root / tile

    def publish(self, tile: str, source: Path) -> None:
        """Copy a tile's metadata.json and scene.py into the tiles folder, replacing older copies.

        Args:
            tile: Geohash.
            source: Tile directory to copy from, e.g. the world repository's `tiles/<geohash>`.
        """
        destination = self.path(tile)
        destination.mkdir(parents=True, exist_ok=True)
        for name in REPOSITORY_FILES:
            if (Path(source) / name).exists():
                shutil.copy2(Path(source) / name, destination / name)

    def fetch_layers(self, tile: str, destination: Path, link: bool = False) -> list[Path]:
        """Copy or symlink a tile's layer files into a directory, skipping files that are already there.

        Layer files never change after a tile is created, so a file that exists at the
        destination is up to date.

        Args:
            tile: Geohash.
            destination: Tile directory in a workspace or an exported tree.
            link: Symlink the files instead of copying them.

        Returns:
            Paths of the files added by this call.
        """
        added = []
        for name in LAYER_FILES:
            source, target = self.path(tile) / name, Path(destination) / name
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                if link:
                    target.symlink_to(source)
                else:
                    shutil.copy2(source, target)
                added.append(target)
        return added


class GitError(RuntimeError):
    """A git command exited non-zero."""

    def __init__(self, args: list[str], result: subprocess.CompletedProcess):
        super().__init__(f"git {' '.join(args)} failed ({result.returncode}):\n{result.stderr.strip() or result.stdout.strip()}")


def run_git(cwd: Path, *args: str, check: bool = True, strip: bool = True) -> str:
    """Run a git command and return its output.

    Args:
        cwd: Repository or workspace directory to run in.
        *args: Arguments after `git`.
        check: Raise GitError on a non-zero exit instead of returning stdout.
        strip: Strip surrounding whitespace. Pass False when leading spaces matter,
            e.g. the status column of `git status --porcelain`.

    Returns:
        Standard output of the command.
    """
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise GitError(list(args), result)
    return result.stdout.strip() if strip else result.stdout


def is_ancestor(cwd: Path, ancestor: str, descendant: str) -> bool:
    """Whether a commit is an ancestor of (or the same as) another, so the second contains the first."""
    return subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant], cwd=cwd, capture_output=True).returncode == 0


def changed_tiles(paths: list[str]) -> list[str]:
    """Tiles touched by a list of repository paths.

    Args:
        paths: Paths relative to the repository root, e.g. from `git diff --name-only`.

    Returns:
        Sorted unique geohashes of the `tiles/<geohash>/...` paths; other paths are ignored.
    """
    return sorted({p.split("/")[1] for p in paths if p.startswith("tiles/") and p.count("/") >= 2})


def write_json(path: Path, value) -> None:
    """Write a JSON file in one step, so a process that dies meanwhile leaves the old file and not half of a new one."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)
