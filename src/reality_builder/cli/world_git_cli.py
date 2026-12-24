"""Provide the wgit command line.

Worker commands run inside a workspace, which defaults to the current directory:
    pull, sync, status, commit, push, rebase, log, usage
World and manager commands take --world_dir:
    init, clone, pull-requests, review, accept, close, workers, activity, geocode, start-worker, stop-worker
"""

import argparse
import json
import os
from pathlib import Path

from omegaconf import OmegaConf
from shapely.geometry import box, shape

from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.geo import geohash


def parse_bbox(text: str) -> tuple[float, ...]:
    """Parse "west,south,east,north" in WGS84 degrees for argparse."""
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 4:
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north")
    return values


def selection(args) -> object:
    """Shapely geometry of a pull selection: --bbox, --tiles, or the first geometry of a GeoJSON --polygon file."""
    if args.bbox:
        return box(*args.bbox)
    if args.tiles:
        return geohash.region(args.tiles)
    geometry = json.loads(Path(args.polygon).read_text())
    if geometry.get("type") == "FeatureCollection":
        geometry = geometry["features"][0]["geometry"]
    elif geometry.get("type") == "Feature":
        geometry = geometry["geometry"]
    return shape(geometry)


def emit(value) -> None:
    """Print a command result as JSON, so agents can parse every command's output."""
    print(json.dumps(value, indent=2, default=str))


def main():
    """Parse arguments and run one command."""
    parser = argparse.ArgumentParser(
        prog="wgit",
        description="Git for location-indexed 3D worlds: pull tiles by location, commit scene edits, push pull requests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def workspace_command(name, help_text):
        """Subcommand that runs inside an agent workspace (--workspace)."""
        command = commands.add_parser(name, help=help_text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        command.add_argument("--workspace", type=Path, default=Path("."), help="Workspace created by wgit clone.")
        return command

    def world_command(name, help_text):
        """Subcommand that runs on a world directory (--world_dir)."""
        command = commands.add_parser(name, help=help_text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        command.add_argument("--world_dir", type=Path, required=True, help="World directory created by wgit init.")
        return command

    init = world_command("init", "Create an empty world with a regional origin.")
    init.add_argument("--name", required=True)
    init.add_argument("--tiles_dir", type=Path, required=True,
                      help="Tiles folder: one complete directory per accepted tile. May be outside --world_dir.")
    init.add_argument("--origin_lon", type=float, required=True)
    init.add_argument("--origin_lat", type=float, required=True)
    init.add_argument("--elevation_cell_size", type=float, default=2.0, help="Elevation lattice spacing in meters.")

    clone = world_command("clone", "Clone a world into a workspace without fetching any tiles.")
    clone.add_argument("--workspace", type=Path, required=True)
    clone.add_argument("--name", required=True, help="Agent name; pull requests come from branch pr/<name>.")

    pull = workspace_command("pull", "Fetch editable tiles covering a selection plus read-only neighbors.")
    group = pull.add_mutually_exclusive_group(required=True)
    group.add_argument("--bbox", type=parse_bbox, help="WGS84 west,south,east,north.")
    group.add_argument("--tiles", nargs="+", help="Geohashes.")
    group.add_argument("--polygon", type=Path, help="GeoJSON polygon file (RFC 7946).")

    workspace_command("sync", "Fast-forward to upstream (accepted tiles) when there are no local commits.")
    workspace_command("status", "Show editable/read-only tiles, changes and uncommitted costs.")

    commit = workspace_command("commit", "Commit scene edits and update each changed tile's metadata.json.")
    commit.add_argument("--message", required=True)
    commit.add_argument("--repair", action="store_true", help="Count this commit as a repair attempt.")

    push = workspace_command("push", "Publish the branch and open or update its pull request.")
    push.add_argument("--title", default=None)

    rebase = workspace_command("rebase", "Replay local commits on the accepted world.")
    rebase.add_argument("--continue_rebase", action="store_true", help="Continue after resolving conflicts.")
    rebase.add_argument("--abort", action="store_true")

    log = workspace_command("log", "Accepted commit history, optionally limited to a location.")
    log.add_argument("--bbox", type=parse_bbox, default=None)

    usage = workspace_command("usage", "Record agent costs for the next commit.")
    usage.add_argument("--claude_code_transcript", type=Path, help="Import token usage from a Claude Code session transcript.")
    usage.add_argument("--codex_session", action="store_true", help="Import token usage from the Codex session that runs this command.")
    usage.add_argument("--transcript_start_line", type=int, default=0,
                       help="First transcript line to import when this transcript has no cursor yet.")
    usage.add_argument("--pricing_config", type=Path, default=None, help="Agent config with token prices; defaults to that of the workspace's latest run.")
    usage.add_argument("--input_tokens", type=int, default=0)
    usage.add_argument("--output_tokens", type=int, default=0)
    usage.add_argument("--cost_usd", type=float, default=0.0)
    usage.add_argument("--elapsed_seconds", type=float, default=0.0)
    usage.add_argument("--renders", type=int, default=0)
    usage.add_argument("--note", default="")

    pull_requests = world_command("pull-requests", "List pull requests, or show one in full.")
    pull_requests.add_argument("--pull_id", type=int, default=None, help="Show this pull request: revisions and reviews.")
    pull_requests.add_argument("--diff", action="store_true", help="With --pull_id, add the pull request's diff.")
    review = world_command("review", "Approve or request changes on a pull request (the manager or a person).")
    review.add_argument("--pull_id", type=int, required=True)
    decision = review.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--request_changes", action="store_true")
    review.add_argument("--notes", default="")
    review.add_argument("--reviewer", default="reviewer")

    accept = world_command("accept", "Merge an approved pull request, publishing its tiles together.")
    accept.add_argument("--pull_id", type=int, required=True)
    accept.add_argument("--reviewer", default="reviewer")

    close = world_command("close", "Close an unmerged pull request without merging it, such as a duplicate.")
    close.add_argument("--pull_id", type=int, required=True)
    close.add_argument("--notes", default="")
    close.add_argument("--reviewer", default="reviewer")

    world_command("workers", "List the world's workers: workspace, editable tiles, latest run and open pull request.")
    activity = world_command("activity", "Latest events of the world, and tool calls and messages of its workers.")
    activity.add_argument("--agent", default=None, help="Only what this worker, the manager or the owner did.")
    activity.add_argument("--limit", type=int, default=50)

    geocode = world_command("geocode", "Find a place by name with OpenStreetMap's Nominatim, and the tiles covering it.")
    geocode.add_argument("--query", required=True, help="Place name or address.")
    geocode.add_argument("--limit", type=int, default=5)

    start = world_command("start-worker", (
        "Start a worker in the background. A new worker gets a cloned workspace and pulls its tiles; a registered one restarts "
        "in its workspace, for example to address review notes or to rebase."))
    start.add_argument("--name", required=True)
    start.add_argument("--workspace", type=Path, default=None, help="Workspace of a new worker.")
    start.add_argument("--tiles", nargs="+", default=None, help="Geohashes the worker may edit; required for a new worker.")
    start.add_argument("--agent_config", type=Path, default=None, help="Agent config; defaults to that of the world's latest manager.")
    start.add_argument("--task", default=None, help="Task text; defaults to reconstructing the editable tiles.")
    stop = world_command("stop-worker", "Stop a running worker, or the manager.")
    stop.add_argument("--name", required=True, help="Worker name, or manager; the manager's workers keep running.")

    args = parser.parse_args()
    run(args)


def run(args) -> None:
    """Dispatch a parsed command."""
    if args.command == "init":
        api = WorldAPI.create(args.world_dir, args.name, args.tiles_dir, args.origin_lon, args.origin_lat, args.elevation_cell_size)
        emit({"world_dir": api.world_dir, "tiles_dir": api.tile_store.root, "repo": api.url})
    elif args.command == "clone":
        world = WorldGit.clone(args.world_dir, args.workspace, args.name)
        emit({"workspace": world.workspace, "branch": world.state["branch"]})
    elif args.command == "pull":
        emit(WorldGit(args.workspace).pull(selection(args)))
    elif args.command == "sync":
        emit(WorldGit(args.workspace).sync())
    elif args.command == "status":
        emit(WorldGit(args.workspace).status())
    elif args.command == "commit":
        emit(WorldGit(args.workspace).commit(args.message, repair=args.repair))
    elif args.command == "push":
        emit(WorldGit(args.workspace).push(args.title))
    elif args.command == "rebase":
        emit(WorldGit(args.workspace).rebase(args.continue_rebase, args.abort))
    elif args.command == "log":
        emit(WorldGit(args.workspace).history(box(*args.bbox) if args.bbox else None))
    elif args.command == "usage":
        record_usage(args)
    elif args.command == "pull-requests":
        api = WorldAPI(args.world_dir)
        if args.pull_id is None:
            emit([{k: p[k] for k in ("id", "branch", "title", "author", "status", "tiles")} for p in api.pull_requests()])
        else:
            emit({**api.pull_request(args.pull_id), **({"diff": api.pull_diff(args.pull_id)} if args.diff else {})})
    elif args.command == "review":
        emit(WorldAPI(args.world_dir).review(args.pull_id, args.approve, args.notes, args.reviewer))
    elif args.command == "accept":
        emit(WorldAPI(args.world_dir).accept(args.pull_id, args.reviewer))
    elif args.command == "close":
        emit(WorldAPI(args.world_dir).close(args.pull_id, args.notes, args.reviewer))
    elif args.command == "workers":
        from reality_builder.agent.agent_utils import world_workers

        emit(world_workers(WorldAPI(args.world_dir)))
    elif args.command == "activity":
        from reality_builder.agent.agent_utils import world_activity

        emit(world_activity(WorldAPI(args.world_dir), agent=args.agent, limit=args.limit))
    elif args.command == "geocode":
        from reality_builder.geo.geocode import geocode

        emit(geocode(args.query, args.limit, WorldAPI(args.world_dir).config["geohash_precision"]))
    elif args.command == "start-worker":
        from reality_builder.agent.agent_utils import start_worker

        emit(start_worker(args.world_dir, args.name, args.agent_config, args.workspace, args.tiles, args.task))
    elif args.command == "stop-worker":
        from reality_builder.agent.agent_utils import stop_run

        emit(stop_run(WorldAPI(args.world_dir), args.name))


def record_usage(args) -> None:
    """Log one usage entry from explicit counts and, optionally, a Claude Code or Codex session.

    The workspace keeps a per-transcript cursor (transcript_cursors.json), so importing
    the same transcript again only charges messages written since the last import.
    """
    world = WorldGit(args.workspace)
    entry = {k: getattr(args, k) for k in ("input_tokens", "output_tokens", "cost_usd", "elapsed_seconds", "renders")}
    if args.claude_code_transcript or args.codex_session:
        from reality_builder.agent.agent_utils import claude_code_usage, codex_transcript, codex_usage, run_config

        # Codex gives every command it runs the ID of its session.
        transcript = codex_transcript(os.environ["CODEX_THREAD_ID"]) if args.codex_session else args.claude_code_transcript
        session_usage = codex_usage if args.codex_session else claude_code_usage
        cursor_path = world.state_dir / "transcript_cursors.json"
        cursors = json.loads(cursor_path.read_text()) if cursor_path.exists() else {}
        key = str(transcript.resolve())
        pricing = OmegaConf.to_container(OmegaConf.load(args.pricing_config or run_config(world.state_dir)).pricing)
        usage = session_usage(transcript, pricing, cursors.get(key, args.transcript_start_line))
        cursors[key] = usage.pop("next_line")
        cursor_path.write_text(json.dumps(cursors, indent=2))
        for field in ("input_tokens", "output_tokens", "cost_usd", "elapsed_seconds"):
            entry[field] += usage[field]
        entry["messages"] = usage["messages"]
    entry["note"] = args.note
    world.log_usage(**entry)
    emit({"recorded": entry, "uncommitted": world.ledger_totals()})


if __name__ == "__main__":
    main()
