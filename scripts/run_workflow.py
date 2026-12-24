r"""Run the manager of a world, or one worker, until its work is done.

Give the manager a goal. It assigns tiles to workers, starts them, reviews and merges their
pull requests, and exits when no worker is running and nothing is left to act on:

    python scripts/run_workflow.py \
        --agent_config configs/agent/claude_code_opus_5_6.yaml \
        --world_dir ~/Projects/data/reality_builder/worlds/sf \
        --task "Build the 4th & King Caltrain station"

Without --task, the manager goes on where the last one stopped or crashed. The manager runs
this script again for every worker, with --workspace and --headless, and a worker can be run
by hand in the same way:

    python scripts/run_workflow.py \
        --agent_config configs/agent/claude_code_opus_5_6.yaml \
        --workspace ~/Projects/data/reality_builder/workspaces/caltrain-north \
        --task "Build the north half of the station"

The config's backend picks the agent: a Claude Code or Codex session on the user's login, or a
loop on the Claude API or the OpenAI Responses API. The config's asset_cache is the folder of
downloaded textures and models that the workers look in first and add to.
"""

import argparse
import sys
from pathlib import Path

from reality_builder.agent.agent import run_manager, run_worker


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the manager of a world (--world_dir), which directs worker agents until its goal is reached, "
            "or run one worker in its workspace (--workspace)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--agent_config", type=Path, required=True,
                        help="Agent config, one of configs/agent/.")
    place = parser.add_mutually_exclusive_group(required=True)
    place.add_argument("--world_dir", type=Path, help="Run the manager of this world, created by `wgit init`.")
    place.add_argument("--workspace", type=Path, help="Run a worker in this workspace, created by `wgit clone` and `pull`.")
    parser.add_argument("--task", default=None,
                        help="Goal for the manager, or task for the worker; a worker's default is to reconstruct its editable tiles.")
    parser.add_argument("--task_file", type=Path, default=None, help="File with the task text (overrides --task).")
    parser.add_argument("--workspaces_dir", type=Path, default=None,
                        help="Where the manager puts new workers' workspaces; defaults to workspaces/ next to the worlds folder.")
    parser.add_argument("--poll_seconds", type=float, default=10.0,
                        help="How often the waiting manager checks for new events and crashed workers.")
    parser.add_argument("--headless", action="store_true",
                        help="Run a Claude Code or Codex worker without its terminal interface; the manager always runs so.")
    args = parser.parse_args()
    task = args.task_file.read_text() if args.task_file else args.task
    try:
        if args.world_dir:
            run_manager(args.agent_config, args.world_dir, args.workspaces_dir, task, args.poll_seconds)
        else:
            run_worker(args.agent_config, args.workspace, task, args.headless)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
