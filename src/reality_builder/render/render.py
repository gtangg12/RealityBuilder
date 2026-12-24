"""Render camera views of joined tiles by building them in headless Blender.

The Renderer writes a job file, runs `blender -b --python blender/main.py -- job.json`, and
returns the rendered image paths together with Blender's build report. The report lists
per-tile errors and, if requested, route checks.
"""

import json
import os
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf

from reality_builder.render.camera import Camera

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "render" / "default.yaml"
BLENDER_MAIN = SRC_DIR / "reality_builder" / "render" / "blender" / "main.py"


class Renderer:
    """Runs render jobs in a headless Blender subprocess.

    Host process                              Blender process
    ------------                              ---------------
    render() writes job.json  ──blender -b──> blender/main.py builds every tile's
                                              scene.py, renders the cameras and
    reads report.json  <───────────────────── writes images + report.json

    Attributes:
        blender: Blender executable.
        settings: Render settings (configs/render/default.yaml `settings`, plus overrides).
        timeout_seconds: Limit for one Blender run.
        asset_cache: Asset cache (see cli/asset_cache.py), which scene code sees as `tile.asset_cache`.
    """

    def __init__(self, blender: Path, settings: dict, timeout_seconds: float = 1800, asset_cache: Path | None = None):
        self.blender = Path(blender).expanduser()
        self.asset_cache = Path(asset_cache).expanduser() if asset_cache else None
        self.settings = settings
        self.timeout_seconds = timeout_seconds
        if not self.blender.exists():
            raise FileNotFoundError(f"Blender not found at {self.blender}; run scripts/download_blender.py or set REALITY_BUILDER_BLENDER")

    @classmethod
    def from_config(cls, **settings) -> "Renderer":
        """Renderer from a render config (see render_config).

        Args:
            **settings: Overrides of the config's `settings` (e.g. samples=16).

        Returns:
            The renderer.
        """
        config = render_config()
        merged = {**OmegaConf.to_container(config.settings, resolve=True), **settings}
        return cls(config.blender, merged, config.timeout_seconds, config.asset_cache)

    def render(
        self,
        tile_dirs: list[Path],
        cameras: list[Camera],
        output_dir: Path,
        route_check_tiles: list[str] | None = None,
        build_tiles: list[str] | None = None,
        export_dir: Path | None = None,
    ) -> dict:
        """Render cameras over the given tiles.

        Args:
            tile_dirs: Tile directories to load into one scene.
            cameras: Views to render; may be empty.
            output_dir: Receives the images, job.json, report.json and blender.log.
            route_check_tiles: Geohashes whose roads get the route check.
            build_tiles: Geohashes whose scene.py runs; None builds every loaded tile. The
                other tiles only supply map and elevation data to their neighbors.
            export_dir: If set, also export each built tile to glTF there, as `<geohash>/<geohash>.gltf`.

        Returns:
            Dictionary with `images` (paths in camera order), `report` (Blender build
            report) and `seconds` (wall-clock time).

        Raises:
            RuntimeError: Blender exited with an error or wrote no report; the message
                ends with the tail of blender.log.
        """
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        job = {
            "src_dir": str(SRC_DIR),
            "tiles": [str(Path(p).resolve()) for p in tile_dirs],
            "asset_cache": str(self.asset_cache.resolve()) if self.asset_cache else None,
            "cameras": [c.to_dict() for c in cameras],
            "settings": self.settings,
            "output_dir": str(output_dir),
            "route_check_tiles": route_check_tiles or [],
            "build_tiles": build_tiles,
            "export_dir": str(Path(export_dir).resolve()) if export_dir else None,
        }
        job_path = output_dir / "job.json"
        job_path.write_text(json.dumps(job, indent=2))
        start = time.time()
        with open(output_dir / "blender.log", "w") as log:
            result = subprocess.run(
                [str(self.blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(BLENDER_MAIN), "--", str(job_path)],
                stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout_seconds,
            )
        report_path = output_dir / "report.json"
        if result.returncode != 0 or not report_path.exists():
            tail = (output_dir / "blender.log").read_text()[-3000:]
            raise RuntimeError(f"Blender failed ({result.returncode}); log tail:\n{tail}")
        report = json.loads(report_path.read_text())
        return {"images": [Path(p) for p in report["images"]], "report": report, "seconds": round(time.time() - start, 1)}


def render_config():
    """The render config: $REALITY_BUILDER_RENDER_CONFIG, else configs/render/default.yaml."""
    return OmegaConf.load(os.environ.get("REALITY_BUILDER_RENDER_CONFIG", DEFAULT_CONFIG))
