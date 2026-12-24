"""Provide the wgit client, which lets an agent check out and edit a world by location.

A world is a Git repository with one directory per geohash tile. A workspace is a sparse,
partial clone of that repository. Cloning fetches the world configuration but no tiles.
Pulling a selection then asks the world API for the tiles
that cover a polygon, which become editable, plus the ring of tiles around them, which
become read-only. Only those tile directories are added to the sparse checkout. Git holds
only each tile's metadata.json and scene.py, so after every pull and sync the client copies
the tiles' layer files (map and elevation) from the world's tiles folder into the workspace.

One edit cycle runs as follows, with the client on the left and the world API on the right:

    clone ──> pull --bbox ──────────────────> ensure_tiles: create missing tiles
                 │                             (OSM map, 3DEP elevation)
                 v
    edit tiles/<geohash>/scene.py, render with wtools
                 │
    usage ──> ledger.jsonl (tokens, renders, time)
                 │
    commit ──> costs split into each changed tile's metadata.json
                 │
    push ──────────────────────────────────> open_pull: the diff of pr/<name> from main
                                                 │
                                             review on the current main ──> accept: merge into main
                                                 │
    rebase <── the diff conflicts with main ─────┘     sync: fast-forward other workspaces

A workspace is laid out like this:

    <workspace>/
        tiles/<geohash>/        pulled tiles; read-only tiles and every layer file are write-protected on disk
        .wgit/                  untracked client state
            state.json          world directory, agent name, branch, editable and read-only tiles
            ledger.jsonl        costs not yet charged to tiles
            ledger_committed.jsonl
"""

import json
import stat
import subprocess
from pathlib import Path

from shapely.geometry import Polygon

from reality_builder.geo import geohash
from reality_builder.cli.world_git_utils import (
    LAYER_FILES, STAT_FIELDS, add_stats, changed_tiles, read_metadata, run_git, split_stats, tile_dir, write_json, write_metadata,
)
from reality_builder.cli.world_api import WorldAPI, utc_now


def merge_metadata(base: dict, upstream: dict, local: dict) -> dict:
    """Three-way merge of a tile's metadata.json during a rebase.

    Both sides only ever add to the cost counters, so the result keeps everything
    upstream wrote and adds the local side's increase over the common base.

    Args:
        base: metadata.json at the merge base.
        upstream: metadata.json on the accepted side.
        local: metadata.json in the replayed local commit.

    Returns:
        Merged metadata.
    """
    merged = json.loads(json.dumps(upstream))
    delta = {k: local.get("stats", {}).get(k, 0) - base.get("stats", {}).get(k, 0) for k in STAT_FIELDS}
    return add_stats(merged, delta)


class WorldGit:
    """Operations on one agent workspace.

    Attributes:
        workspace: Workspace root (a sparse, partial clone of the world repo).
        state_dir: Untracked client state, `<workspace>/.wgit`.
        state: Contents of state.json.
        api: World API of the world this workspace was cloned from.
    """

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        self.state_dir = self.workspace / ".wgit"
        self.state = json.loads((self.state_dir / "state.json").read_text())
        self.api = WorldAPI(Path(self.state["world_dir"]))

    @classmethod
    def clone(cls, world_dir: Path, workspace: Path, name: str, register: bool = True) -> "WorldGit":
        """Create a workspace with the world configuration and no tiles.

        Blobs are fetched lazily (`--filter=blob:none`), so later pulls only download
        the tiles that enter the sparse checkout.

        Args:
            world_dir: World directory created by `wgit init`.
            workspace: New directory for the clone.
            name: Agent name; used as the git author and in the branch `pr/<name>`.
            register: List the workspace among the world's workers.

        Returns:
            The new workspace.
        """
        api = WorldAPI(world_dir)
        workspace = Path(workspace).resolve()
        workspace.parent.mkdir(parents=True, exist_ok=True)
        run_git(workspace.parent, "clone", "--filter=blob:none", "--sparse", api.url, str(workspace))
        # `init --cone` then `set` works on every git with partial clone (`set --cone` needs git >= 2.35).
        run_git(workspace, "sparse-checkout", "init", "--cone")
        run_git(workspace, "config", "user.name", name)
        run_git(workspace, "config", "user.email", f"{name}@wgit")
        state_dir = workspace / ".wgit"
        state_dir.mkdir()
        with open(workspace / ".git" / "info" / "exclude", "a") as f:
            f.write(".wgit/\n.codex/\n")
        state = {"world_dir": str(api.world_dir), "name": name, "branch": f"pr/{name}", "editable": [], "readonly": []}
        write_json(state_dir / "state.json", state)
        if register:
            api.register_worker(name, workspace, state["branch"])
        return cls(workspace)

    def git(self, *args: str, check: bool = True) -> str:
        """Run git in the workspace and return its stripped stdout."""
        return run_git(self.workspace, *args, check=check)

    def save_state(self) -> None:
        """Write the in-memory state back to state.json."""
        write_json(self.state_dir / "state.json", self.state)

    @property
    def tiles(self) -> list[str]:
        """Every pulled tile, editable and read-only, sorted."""
        return sorted(self.state["editable"] + self.state["readonly"])

    def tile_path(self, tile: str) -> Path:
        """Directory of a tile in this workspace."""
        return tile_dir(self.workspace, tile)

    def apply_permissions(self) -> None:
        """Write-protect read-only tiles and every layer file on disk, and make the rest of editable tiles writable."""
        for tile in self.tiles:
            path = self.tile_path(tile)
            if not path.exists():
                continue
            for file in path.rglob("*"):
                if file.is_file():
                    readonly = tile in self.state["readonly"] or file.name in LAYER_FILES
                    mode = file.stat().st_mode
                    file.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH) if readonly else mode | stat.S_IWUSR)

    def fetch_layers(self) -> int:
        """Copy the layer files of every pulled tile from the tiles folder into the workspace.

        Returns:
            Number of files copied.
        """
        return sum(len(self.api.tile_store.fetch_layers(t, self.tile_path(t))) for t in self.tiles if self.tile_path(t).exists())

    def sync(self) -> dict:
        """Fetch accepted commits and fast-forward when there are no local commits.

        With local commits the workspace stays where it is; `rebase` moves them onto main.

        Returns:
            {"ahead", "behind", "fast_forwarded"}: commit counts relative to origin/main
            after the call, and whether a fast-forward happened.
        """
        self.git("fetch", "origin")
        ahead = int(self.git("rev-list", "--count", "origin/main..HEAD"))
        behind = int(self.git("rev-list", "--count", "HEAD..origin/main"))
        fast_forwarded = bool(behind and not ahead)
        if fast_forwarded:
            self.unlock_readonly()
            self.git("merge", "--ff-only", "origin/main")
        self.fetch_layers()
        self.apply_permissions()
        return {"ahead": ahead, "behind": 0 if fast_forwarded else behind, "fast_forwarded": fast_forwarded}

    def unlock_readonly(self) -> None:
        """Make read-only tiles writable again so git can update them."""
        for tile in self.state["readonly"]:
            for file in self.tile_path(tile).rglob("*") if self.tile_path(tile).exists() else []:
                if file.is_file():
                    file.chmod(file.stat().st_mode | stat.S_IWUSR)

    def pull(self, polygon: Polygon) -> dict:
        """Add the tiles covering a selection as editable, and the ring around them as read-only.

        Pulls accumulate: earlier editable tiles stay editable, and a read-only tile
        becomes editable when a later selection covers it.

        Args:
            polygon: Selection in WGS84 (longitude, latitude) degrees.

        Returns:
            {"selected", "editable", "readonly", "created", "ahead", "behind",
            "fast_forwarded"}: tiles covered by this selection, all editable and
            read-only tiles after the pull, tiles the API had to create, and the sync result.
        """
        selected = geohash.cover(polygon, self.api.config["geohash_precision"])
        editable = sorted(set(self.state["editable"]) | set(selected))
        readonly = sorted((set(geohash.ring(editable)) | set(self.state["readonly"])) - set(editable))
        created = self.api.ensure_tiles(editable + readonly)
        sync = self.sync()
        self.unlock_readonly()
        self.git("sparse-checkout", "set", *[f"tiles/{t}" for t in editable + readonly])
        self.state.update(editable=editable, readonly=readonly)
        self.save_state()
        self.fetch_layers()
        self.apply_permissions()
        return {"selected": selected, "editable": editable, "readonly": readonly, "created": created, **sync}

    def changed_paths(self) -> list[str]:
        """Uncommitted changes under tiles/ (modified, added, deleted or untracked), relative to the root."""
        # -z lists a rename as "R  new\0old", so the path after the status column is the current one.
        entries = run_git(self.workspace, "status", "--porcelain=v1", "-z", "-uall", "--", "tiles", strip=False).split("\0")
        paths, k = [], 0
        while k < len(entries):
            entry = entries[k]
            if len(entry) > 3:
                paths.append(entry[3:])
            k += 2 if entry[:1] in ("R", "C") else 1
        return paths

    def status(self) -> dict:
        """Summary for `wgit status`.

        Returns:
            {"name", "editable", "readonly", "changed_tiles", "ahead", "behind",
            "uncommitted_ledger", "asset_cache"}: the agent, its tiles, tiles with uncommitted
            edits, commit counts relative to origin/main, costs not yet charged to tiles, and
            the asset cache that renders read.
        """
        from reality_builder.render.render import render_config

        self.git("fetch", "origin")
        return {
            "name": self.state["name"],
            "editable": self.state["editable"],
            "readonly": self.state["readonly"],
            "changed_tiles": changed_tiles(self.changed_paths()),
            "ahead": int(self.git("rev-list", "--count", "origin/main..HEAD")),
            "behind": int(self.git("rev-list", "--count", "HEAD..origin/main")),
            "uncommitted_ledger": self.ledger_totals(),
            "asset_cache": str(render_config().asset_cache),
        }

    def log_usage(self, **entry) -> None:
        """Append agent costs to the ledger that the next commit charges to tiles.

        Args:
            **entry: STAT_FIELDS counters (input_tokens, output_tokens, renders,
                elapsed_seconds, cost_usd, ...) plus free-form fields such as `note`.
        """
        entry = {"time": utc_now(), **entry}
        with open(self.state_dir / "ledger.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def ledger_entries(self) -> list[dict]:
        """Uncommitted ledger entries, oldest first."""
        path = self.state_dir / "ledger.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []

    def ledger_totals(self) -> dict:
        """Sum of the uncommitted ledger entries for each STAT_FIELDS counter."""
        totals = {k: 0 for k in STAT_FIELDS}
        for entry in self.ledger_entries():
            for key in STAT_FIELDS:
                totals[key] += entry.get(key, 0)
        return totals

    def commit(self, message: str, repair: bool = False) -> dict:
        """Commit edits to editable tiles, charging the ledger's costs to each changed tile's metadata.json.

        The ledger total is split evenly across the changed tiles (tile.split_stats),
        each tile counts one edit, and the ledger moves to ledger_committed.jsonl.

        A repair that changed no tile files (e.g. a fix in the shared tooling) charges the tiles
        of the open branch instead, so failed and repeated attempts stay in the per-tile cost.

        Args:
            message: Commit message.
            repair: Count this commit as a repair attempt on each charged tile.

        Returns:
            {"commit", "tiles", "stats"}: new commit SHA, charged tiles and the ledger totals.

        Raises:
            RuntimeError: Nothing to commit.
            PermissionError: A read-only tile was changed.
        """
        tiles = changed_tiles(self.changed_paths())
        if not tiles and repair:
            tiles = self.affected_tiles()
        if not tiles:
            raise RuntimeError("No tile changes to commit")
        protected = [t for t in tiles if t not in self.state["editable"]]
        if protected:
            raise PermissionError(f"Read-only tiles changed: {', '.join(protected)}. Restore them with `git checkout -- tiles/<geohash>`.")
        totals = self.ledger_totals()
        for tile, share in zip(tiles, split_stats(totals, len(tiles))):
            share["edits"] += 1
            share["repair_attempts"] += int(repair)
            path = self.tile_path(tile)
            write_metadata(path, add_stats(read_metadata(path), share))
        self.git("add", "-A", "--", *[f"tiles/{t}" for t in tiles])
        self.git("commit", "-m", message)
        sha = self.git("rev-parse", "HEAD")
        entries = self.ledger_entries()
        with open(self.state_dir / "ledger_committed.jsonl", "a") as f:
            for entry in entries:
                f.write(json.dumps({**entry, "commit": sha}) + "\n")
        (self.state_dir / "ledger.jsonl").unlink(missing_ok=True)
        return {"commit": sha, "tiles": tiles, "stats": totals}

    def merge_base(self) -> str:
        """Last accepted commit that the local branch is built on."""
        return self.git("merge-base", "HEAD", "origin/main")

    def affected_tiles(self) -> list[str]:
        """Tiles changed by local commits that are not yet accepted."""
        return changed_tiles(self.git("diff", "--name-only", self.merge_base(), "HEAD", "--", "tiles").splitlines())

    def push(self, title: str | None = None) -> dict:
        """Publish the branch and open a pull request, or add a revision to its open one.

        Args:
            title: Pull request title; defaults to the last commit subject.

        Returns:
            The pull request record (see WorldAPI.open_pull).

        Raises:
            RuntimeError: No committed tile changes.
        """
        self.git("fetch", "origin")
        affected = self.affected_tiles()
        if not affected:
            raise RuntimeError("No committed tile changes to push")
        self.git("push", "--force", "origin", f"HEAD:refs/heads/{self.state['branch']}")
        title = title or self.git("log", "-1", "--format=%s")
        return self.api.open_pull(self.state["branch"], title, self.state["name"], affected)

    def rebase(self, continue_rebase: bool = False, abort: bool = False) -> dict:
        """Replay local commits on the accepted world.

        Conflicting metadata.json files merge automatically; any other conflict stops the
        rebase and is returned for the agent to resolve before `rebase --continue_rebase`,
        which takes a file without conflict markers as resolved.

        Args:
            continue_rebase: Continue after resolving conflicts instead of starting.
            abort: Abandon the rebase in progress.

        Returns:
            {"status": "rebased", "affected"} on success,
            {"status": "conflict", "files"} when files need manual resolution, or
            {"status": "aborted"}.
        """
        self.unlock_readonly()
        try:
            if abort:
                self.git("rebase", "--abort")
                return {"status": "aborted"}
            if continue_rebase:
                self.stage_resolved()
            else:
                self.git("fetch", "origin")
            result = self.rebase_step("--continue" if continue_rebase else "origin/main")
            while result.returncode != 0:
                conflicted = self.conflicted_paths()
                if not conflicted:
                    raise RuntimeError(f"git rebase failed:\n{result.stderr or result.stdout}")
                manual = [f for f in conflicted if not f.endswith("/metadata.json")]
                if manual:
                    return {"status": "conflict", "files": manual}
                for path in conflicted:
                    self.resolve_metadata_conflict(path)
                result = self.rebase_step("--continue")
        finally:
            self.apply_permissions()
        return {"status": "rebased", "affected": self.affected_tiles()}

    def rebase_step(self, argument: str) -> subprocess.CompletedProcess:
        """Run one `git rebase <argument>` without opening an editor; the caller inspects the result."""
        return subprocess.run(
            ["git", "-c", "core.editor=true", "rebase", argument], cwd=self.workspace, capture_output=True, text=True
        )

    def conflicted_paths(self) -> list[str]:
        """Files with unresolved conflicts, relative to the root."""
        return self.git("diff", "--name-only", "--diff-filter=U").splitlines()

    def stage_resolved(self) -> None:
        """Stage every conflicted scene file that no longer holds conflict markers."""
        for path in self.conflicted_paths():
            if not path.endswith("/metadata.json") and "<<<<<<< " not in (self.workspace / path).read_text():
                self.git("add", path)

    def resolve_metadata_conflict(self, path: str) -> None:
        """Resolve a conflicted metadata.json with merge_metadata and stage it."""
        # During a rebase, stage 2 is the accepted (upstream) side and stage 3 the replayed local commit.
        base, upstream, local = (json.loads(self.git("show", f":{stage}:{path}")) for stage in (1, 2, 3))
        (self.workspace / path).write_text(json.dumps(merge_metadata(base, upstream, local), indent=2, sort_keys=True) + "\n")
        self.git("add", path)

    def render_tiles(self, tiles: list[str]) -> list[Path]:
        """Tile directories to build when rendering some tiles: the tiles plus every pulled neighbor."""
        context = set(tiles) | {n for t in tiles for n in geohash.neighbors(t)}
        return [self.tile_path(t) for t in sorted(context) if (self.tile_path(t) / "metadata.json").exists()]

    def history(self, polygon: Polygon | None = None) -> list[dict]:
        """Accepted commits touching the tiles under a WGS84 polygon, or all tiles when None (see WorldAPI.history)."""
        tiles = geohash.cover(polygon, self.api.config["geohash_precision"]) if polygon is not None else None
        return self.api.history(tiles)
