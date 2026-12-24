# RealityBuilder

RealityBuilder has coding agents rebuild the real world as 3D scenes, one map tile at a time.
Each tile is a Python program, `scene.py`, that a worker agent writes from open map data,
terrain, aerial imagery and street photos, and that Blender runs to build the tile. Workers
check out tiles by location with **wgit**, a layer over git, and submit their edits as pull
requests. A manager agent takes goals from the owner of a world, such as "build the Caltrain
station in San Francisco", assigns the tiles to workers, and reviews and merges their pull
requests one at a time.

`notebooks/demo.ipynb` runs the whole cycle on a new world.

## How it works

```mermaid
flowchart TB
    you([You]) -- goal --> manager[Manager]
    manager -- "tiles and a task" --> worker["Workers<br/>edit scene.py, render,<br/>compare with photos"]
    sources[("OpenStreetMap,<br/>USGS terrain")] -- "wgit pull" --> worker
    photos[("Aerial images,<br/>photos, 3D assets")] -- wtools --> worker
    worker -- "wgit push" --> pull[Pull request]
    pull -- "manager renders it<br/>and asks for fixes" --> worker
    pull -- "manager accepts it" --> world[("World<br/>git repo and tiles folder")]
    world -- "wgit rebase" --> worker
    world --> viewer[world-viewer]
```

- **Tiles.** The world is cut into tiles of about 120 m × 150 m (geohash-7 cells). Every tile of
  a world uses the same coordinates, in meters: x is east, y is north, z is up.
- **Scene code.** Each tile has a `scene.py` that builds it in Blender. We give the worker two
  functions: `build_terrain()` makes the ground, and `drape()` lays a flat shape, such as a
  street, on it. The worker writes the rest itself with `bpy`. It uses OpenStreetMap data first,
  and aerial images, street photos and photos it finds on the internet for what the map does not
  say.
- **Assets.** Textures and models are downloaded once, into a folder that all workers share. Each
  asset is saved with its source and its license.
- **wgit.** It works like git. `wgit init` makes a new world. `wgit clone` makes a worker its own
  copy. `wgit pull` gets the tiles the worker will edit, and the tiles around them, which it can
  only read. wgit also keeps track of what each tile cost to build.
- **Manager and workers.** The manager splits the work between the workers. A worker opens a pull
  request when it is done. The manager renders the change, then approves it or asks for fixes.
  Pull requests merge one at a time, and after each merge the manager checks the remaining ones
  again. If a pull request conflicts with the world, its worker rebases it.
- **Crashes.** The manager and each worker are separate programs. Every push, review, merge and
  crash is written to one file, `events.jsonl`, which the manager reads. If a worker crashes, the
  manager can restart it. If the manager crashes, start it again and it continues where it stopped.
- **Logs.** Every run saves its full log in the world's `transcripts/` folder: what the agent
  said, did and saw, with times. A run can be replayed from it later.
- **Tile edges.** Roads and ground line up where two tiles meet. A building that crosses an edge
  belongs to only one of the tiles.

A tile folder:

```text
tiles/<geohash>/
    scene.py             build(tile): the Blender code that builds the tile
    metadata.json        bounds, origin, layer sources, feature counts, costs charged by commits
    map.npz              OpenStreetMap features in local meters: roads, junctions, crossings,
                         curbs, rails, buildings, areas and points, with their tags
    map_elevation.npz    terrain heights on a 2 m lattice from USGS 3DEP
    map.png              previews of the two layers
    map_elevation.png
```

git versions `scene.py` and `metadata.json`. The world API writes the other files when it
creates the tile, and a tiles folder holds every accepted tile complete.

## Setup

Linux with git ≥ 2.27 and Python ≥ 3.10. An NVIDIA GPU is optional; Cycles falls back to the CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,agent]"

python scripts/download_blender.py \
    --install_dir ~/data/reality_builder/blender \
    --version 4.5.18

python scripts/download_sky.py \
    --asset_cache ~/Projects/data/reality_builder/assets

python -m pytest
```

Both scripts write a `download.yaml` with checksums. The sky is a photograph that lights the renders. Map data (OpenStreetMap, USGS 3DEP
terrain, NAIP aerials, Wikimedia Commons photos) is downloaded when a tile is first created and
cached in the world directory.

## Usage

### Create a world

```bash
wgit init \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --tiles_dir ~/Projects/data/reality_builder/worlds/<world>/tiles \
    --name <world> \
    --origin_lon <lon> \
    --origin_lat <lat>
```

### Run the agents

Give the manager a goal. It starts the workers itself and exits when no worker is running and
nothing is left to do:

```bash
python scripts/run_workflow.py \
    --agent_config configs/agent/claude_code_opus_5_6.yaml \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --task "Build the Caltrain station in San Francisco"
```

Stopping the manager (Ctrl-C) leaves its workers running. Without `--task`, the command goes on
where the last manager stopped or crashed. The manager's system prompt is
`src/reality_builder/agent/system_prompt_manager.md`.

The config picks the agent:

| Config in `configs/agent/`      | What runs                             | What pays          |
| ------------------------------- | ------------------------------------- | ------------------ |
| `claude_code_opus_5_6.yaml`     | the Claude Code program               | your Claude login  |
| `codex_gpt_6_3_astra.yaml`      | the Codex program                     | your ChatGPT login |
| `claude_api_opus_5_5.yaml`      | our own agent loop, on the Claude API | API credits        |
| `openai_api_gpt_6_3_astra.yaml` | our own agent loop, on the OpenAI API | API credits        |

Install and log in to Claude Code or Codex (`codex login`) before using it. The two APIs need
credentials:

```bash
# Claude API
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

# OpenAI API
export OPENAI_API_KEY=<key>
```

### Worker

To run a worker by hand, clone a workspace, pull an area, and run the same script on the
workspace. A Claude Code or Codex worker opens interactively, or in the background with
`--headless`.

```bash
wgit clone \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --workspace ~/Projects/data/reality_builder/workspaces/<worker> \
    --name <worker>

wgit pull \
    --workspace ~/Projects/data/reality_builder/workspaces/<worker> \
    --bbox=<west>,<south>,<east>,<north>

python scripts/run_workflow.py \
    --agent_config configs/agent/claude_code_opus_5_6.yaml \
    --workspace ~/Projects/data/reality_builder/workspaces/<worker>
```

One worker can also do the whole job: say in its task that there is no manager, and that it
reviews and accepts its own pull requests.

A worker gets the system prompt in `src/reality_builder/agent/system_prompt.md` and a default
task, which `--task` replaces. It edits `scene.py` in its editable tiles and works with these
commands; each prints JSON, and `--help` lists its options.

```bash
wtools overview          # the pulled tiles over the aerial, with OSM features and local gridlines
wtools photos            # geotagged street photos near the editable tiles
wtools roads             # road pieces from the map
wtools features --kind building   # curbs, rails, areas, buildings or points from the map, with their tags
wtools height --xy <x>,<y>
```

Assets come from the cache, the agent config's `asset_cache`
(`~/Projects/data/reality_builder/assets` by default). The worker looks there first and adds
what is missing:

```bash
wtools assets --query <text>
wtools asset-download \
    --name <source>/<name> \
    --urls <url> \
    --license <license> \
    --notes "<what it is, its real-world size, its source page>"
```

Renders are deterministic (Cycles uses a fixed seed), and a render's `errors` hold each tile's
`scene.py` traceback. `--route_check` drives every OSM vehicle road of the editable tiles and
needs a surface labeled `"road"` under it without steps; it must pass before a commit.

```bash
wtools view \
    --name <name> \
    --eye <x>,<y>,<z> \
    --target <x>,<y>,<z>
wtools top-down \
    --name <name> \
    --center <x>,<y> \
    --size <width>,<height>
wtools compare-aerial \
    --center <x>,<y> \
    --size <width>,<height>
```

Push opens a pull request, which is the branch's diff from main. If it conflicts with main,
`wgit rebase` replays the worker's commits on the accepted world, resolving `metadata.json`
itself and stopping at conflicted `scene.py` files until `--continue_rebase`. `wgit sync`
brings a workspace without local commits up to date. Before each commit, a Claude Code session
charges its tokens with `wgit usage --claude_code_transcript <transcript.jsonl>` and a Codex
session with `wgit usage --codex_session`; our own loop does it by itself.

```bash
wgit commit --message "<one sentence>"
wgit push

wgit rebase
wgit rebase --continue_rebase
wgit rebase --abort
wgit sync
```

### Manager

The manager agent runs these commands, and so can you. `geocode` finds a place and the tiles
covering it. `start-worker` starts a worker in the background, with the manager's agent config
unless it is given another: a new worker gets a workspace and its tiles, and a registered one
restarts in its workspace with a new task. `stop-worker` stops a worker, or the manager with
`--name manager`. `workers` and `activity` show what every worker is doing. `review` records a
decision on a pull request's latest revision; after `--request_changes`, the author's next push
adds a revision. `accept` merges an approved pull request into the accepted world and publishes
its tiles; it refuses if the branch moved or another pull request merged after the review, or if
the diff conflicts with main. `close` closes a pull request without merging it, such as a
duplicate.

```bash
wgit pull-requests --world_dir ~/Projects/data/reality_builder/worlds/<world>
wgit pull-requests \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --pull_id <id> \
    --diff

wgit review \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --pull_id <id> \
    --approve \
    --notes "<notes>"

wgit accept \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --pull_id <id>

wgit geocode \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --query "<place>"
wgit workers --world_dir ~/Projects/data/reality_builder/worlds/<world>
wgit activity --world_dir ~/Projects/data/reality_builder/worlds/<world>

wgit start-worker \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --name <worker> \
    --workspace ~/Projects/data/reality_builder/workspaces/<worker> \
    --tiles <geohash> <geohash> \
    --task "<task>"
wgit stop-worker \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --name <worker>
```

## Viewer

```bash
world-viewer \
    --world_dir ~/Projects/data/reality_builder/worlds/<world> \
    --port 8765
```

Open http://localhost:8765, select tiles on the map and press **Load selection**. Drag to
orbit; **F** walks (**WASD**, **Shift** to run, **Space** to jump), **G** flies, and **Render
view** renders the camera with Cycles.

**Showing** picks what the 3D view shows: the accepted world at any commit, the latest revision
of an open pull request, or a worker's workspace, which rebuilds as the worker saves its scenes.
The **Manager** tab on the right shows the pull requests with their reviews above the
conversation with the manager agent, and you can review and accept pull requests there too. The
other tabs list the workers and their activity.

The viewer is only an interface: the agents run without it, and closing it stops none of them. A
goal typed into the **Manager** tab goes to the running manager, or starts one on
`--manager_config`, `configs/agent/claude_code_opus_5_6.yaml` by default.
