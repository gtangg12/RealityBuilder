"""Implement the agent's tool calls on a wgit workspace.

Every tool reads the files that `wgit pull` placed in the workspace. Only `aerial`, `photos`
and `asset_download` reach the network, and all three keep what they fetch: imagery in the
world's cache, assets in the asset cache. Renders are charged to the workspace ledger, so the
next commit records them in each tile's metadata.json.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from reality_builder.geo import geohash
from reality_builder.geo.imagery.imagery_aerial import fetch_aerial
from reality_builder.geo.imagery.imagery_street import download_photos
from reality_builder.geo.map.map_data import VEHICLE_CLASSES, MapData
from reality_builder.geo.elevation.grid import ElevationGrid
from reality_builder.render.camera import Camera, perspective_camera, top_down_camera
from reality_builder.render.render import Renderer, render_config
from reality_builder.render.camera_alignment import align_camera
from reality_builder.cli.asset_cache import AssetCache
from reality_builder.cli.world_git import WorldGit


class Toolbox:
    """Agent tool calls on a wgit workspace (the wtools commands).

    Outputs go under .wgit/tools/.

    Attributes:
        world: Workspace client.
        frame: Local frame of the world.
        output: Directory for tool outputs.
    """

    def __init__(self, workspace: Path):
        self.world = WorldGit(workspace)
        self.frame = self.world.api.frame
        self.output = self.world.state_dir / "tools"

    def _tile_files(self, name: str) -> list[Path]:
        """Paths of a file (e.g. "map.npz") in every pulled tile that has it."""
        return [self.world.tile_path(t) / name for t in self.world.tiles if (self.world.tile_path(t) / name).exists()]

    def roads(self, bounds: tuple[float, float, float, float] | None = None) -> list[dict]:
        """Road pieces in local (xmin, ymin, xmax, ymax) bounds from the pulled tiles' map.npz.

        Returns:
            MapData.roads records plus `tile`, with points rounded to centimeters.
        """
        roads = []
        for path in self._tile_files("map.npz"):
            for road in MapData.load(path).roads(bounds):
                road["tile"] = path.parent.name
                road["points"] = np.round(road["points"], 2).tolist()
                roads.append(road)
        return roads

    def features(self, kind: str, bounds: tuple[float, float, float, float] | None = None) -> list[dict]:
        """Map features of one kind in local (xmin, ymin, xmax, ymax) bounds from the pulled tiles' map.npz.

        Returns:
            MapData.features records plus `tile`, with points rounded to centimeters.
        """
        features = []
        for path in self._tile_files("map.npz"):
            for feature in MapData.load(path).features(kind, bounds):
                feature["tile"] = path.parent.name
                feature["points"] = np.round(feature["points"], 2).tolist()
                features.append(feature)
        return features

    def height(self, x: float, y: float) -> float:
        """Terrain height at local (x, y) by bilinear interpolation; NaN where unknown."""
        tile = geohash.encode(*self.frame.to_lonlat(x, y))
        path = self.world.tile_path(tile) / "map_elevation.npz"
        return float(ElevationGrid.load(path).height(x, y)) if path.exists() else float("nan")

    def to_local(self, lon: float, lat: float) -> list[float]:
        """Local [x, y] in meters (millimeter precision) of a WGS84 point."""
        return np.round(self.frame.to_local(lon, lat), 3).tolist()

    def to_lonlat(self, x: float, y: float) -> list[float]:
        """WGS84 [lon, lat] (7 decimals, about 1 cm) of a local point."""
        return np.round(self.frame.to_lonlat(x, y), 7).tolist()

    def render(self, cameras: list[Camera], tiles: list[str] | None = None, name: str = "render",
               route_check: bool = False, **settings) -> dict:
        """Render cameras over the editable tiles (or the given ones) plus their pulled neighbors.

        Args:
            cameras: Views to render.
            tiles: Tiles to render around; defaults to the editable tiles.
            name: Output subdirectory under .wgit/tools/.
            route_check: Run the route check on the roads of `tiles`.
            **settings: Render setting overrides, e.g. samples=16.

        Returns:
            Renderer.render result: images, report and seconds.
        """
        tiles = tiles or self.world.state["editable"]
        output = self.output / name
        renderer = Renderer.from_config(**settings)
        result = renderer.render(self.world.render_tiles(tiles), cameras, output, route_check_tiles=tiles if route_check else None)
        self.world.log_usage(renders=len(cameras))
        return result

    def view(self, name: str, eye, target, fov: float = 60.0, width: int = 1280, height: int = 720, **settings) -> dict:
        """Perspective render from eye toward target (local meters) with a horizontal fov in degrees."""
        return self.render([perspective_camera(name, eye, target, width, height, fov)], name=name, **settings)

    def top_down(self, name: str, center, width_meters: float, height_meters: float, pixels_per_meter: float = 6.0, **settings) -> dict:
        """Orthographic north-up render of a local rectangle (same framing as aerial)."""
        return self.render([top_down_camera(name, center, width_meters, height_meters, pixels_per_meter)], name=name, **settings)

    def aerial(self, center, width_meters: float, height_meters: float, pixels_per_meter: float = 4.0) -> Path:
        """North-up aerial photo of a local rectangle (same framing as top_down).

        Args:
            center: Rectangle center in local meters.
            width_meters: East-west extent.
            height_meters: North-south extent.
            pixels_per_meter: Output resolution.

        Returns:
            Path of the saved PNG.
        """
        image = fetch_aerial(self.frame, center, width_meters, height_meters, pixels_per_meter, self.world.api.cache / "aerial")
        path = self.output / "aerial" / f"aerial_{center[0]:.0f}_{center[1]:.0f}_{width_meters:.0f}x{height_meters:.0f}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return path

    def compare_aerial(self, name: str, center, width_meters: float, height_meters: float, pixels_per_meter: float = 4.0) -> Path:
        """Aerial photo | top-down render | 50% blend, to check road edges and footprints.

            +----------+   +----------+   +----------+
            |  aerial  |   |  render  |   |  blend   |
            +----------+   +----------+   +----------+

        Args:
            name: Render name; the image is saved as <name>/<name>_compare.png.
            center: Rectangle center in local meters.
            width_meters: East-west extent.
            height_meters: North-south extent.
            pixels_per_meter: Resolution of both images.

        Returns:
            Path of the comparison image.
        """
        aerial = Image.open(self.aerial(center, width_meters, height_meters, pixels_per_meter)).convert("RGB")
        render = Image.open(self.top_down(name, center, width_meters, height_meters, pixels_per_meter)["images"][0]).convert("RGB")
        render = render.resize(aerial.size)
        canvas = Image.new("RGB", (aerial.width * 3 + 16, aerial.height), (255, 255, 255))
        for k, image in enumerate((aerial, render, Image.blend(aerial, render, 0.5))):
            canvas.paste(image, (k * (aerial.width + 8), 0))
        path = self.output / name / f"{name}_compare.png"
        canvas.save(path)
        return path

    def photos(self, radius_meters: float = 200.0, limit: int = 40) -> list[dict]:
        """Download geotagged Commons photos around the editable tiles; returns records with local positions.

        Args:
            radius_meters: Search radius around the center of the editable tiles.
            limit: Maximum number of photos.

        Returns:
            photos.json records (see download_photos) plus `local` [x, y]; also written
            to .wgit/photos/photos.json.
        """
        paths = [self.world.tile_path(t) / "map.npz" for t in self.world.state["editable"]]
        corners = np.vstack([MapData.load(p).corners for p in paths if p.exists()])
        center = corners.mean(axis=0)
        lon, lat = self.frame.to_lonlat(*center)
        records = download_photos(lon, lat, radius_meters, self.world.state_dir / "photos", limit)
        for record in records:
            record["local"] = self.to_local(record["lon"], record["lat"])
        (self.world.state_dir / "photos" / "photos.json").write_text(json.dumps(records, indent=2))
        return records

    def align(self, pixels, points, width: int, height: int, fov_degrees: float | None = None) -> dict:
        """Camera of a photo from landmark correspondences (see camera_alignment.align_camera)."""
        return align_camera(np.asarray(pixels), np.asarray(points), width, height, fov_degrees)

    def overview(self, aerial: bool = True, pixels_per_meter: float = 2.0) -> Path:
        """Map of every pulled tile with local-coordinate gridlines, OSM features and the editable set shaded.

        Gridlines every 20 m let the agent read local coordinates off the map for cameras
        and object placement.

        Args:
            aerial: Draw the aerial photo underneath.
            pixels_per_meter: Resolution of the aerial photo.

        Returns:
            Path of the saved PNG.
        """
        maps = {p.parent.name: MapData.load(p) for p in self._tile_files("map.npz")}
        corners = np.vstack([m.corners for m in maps.values()])
        (xmin, ymin), (xmax, ymax) = corners.min(axis=0), corners.max(axis=0)
        fig, ax = plt.subplots(figsize=(14, 14 * (ymax - ymin) / (xmax - xmin)), dpi=110)
        if aerial:
            image = self.aerial(((xmin + xmax) / 2, (ymin + ymax) / 2), xmax - xmin, ymax - ymin, pixels_per_meter)
            ax.imshow(Image.open(image), extent=(xmin, xmax, ymin, ymax), alpha=0.85)
        for tile, map_data in maps.items():
            ring = np.vstack([map_data.corners, map_data.corners[:1]])
            editable = tile in self.world.state["editable"]
            if editable:
                ax.fill(ring[:, 0], ring[:, 1], color="#2e8b57", alpha=0.12)
            ax.plot(ring[:, 0], ring[:, 1], color="#2e8b57" if editable else "#555555", linewidth=1.6 if editable else 0.8)
            cx, cy = map_data.corners.mean(axis=0)
            ax.text(cx, cy, tile + ("" if editable else "\n(read-only)"), ha="center", va="center", fontsize=8,
                    color="#0b4f2c" if editable else "#333333", alpha=0.8)
            for k in range(map_data.count("building")):
                ring = map_data.points("building", k)
                ax.plot(*np.vstack([ring, ring[:1]]).T, color="#c0392b", linewidth=0.7)
            for road in map_data.roads():
                points = road["points"]
                ax.plot(points[:, 0], points[:, 1], color="#f1c40f" if road["highway"] in VEHICLE_CLASSES else "#3498db", linewidth=1.0)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(np.arange(np.ceil(xmin / 20) * 20, xmax, 20))
        ax.set_yticks(np.arange(np.ceil(ymin / 20) * 20, ymax, 20))
        ax.tick_params(labelsize=6)
        plt.setp(ax.get_xticklabels(), rotation=90)
        ax.grid(color="white", linewidth=0.3, alpha=0.6)
        ax.set_aspect("equal")
        ax.set_title("Pulled tiles (local meters: x east, y north). Red: OSM buildings, yellow: roads, blue: paths", fontsize=9)
        path = self.output / "overview.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    def assets(self, query: str = "") -> list[dict]:
        """Assets in the asset cache whose name or notes contain `query`: folder, name, version, license, notes, files."""
        cache = AssetCache(render_config().asset_cache)
        return [{**{k: e.get(k) for k in ("folder", "name", "version", "license", "notes")}, "files": [f["path"] for f in e.get("files", [])]}
                for e in cache.entries(query)]

    def asset_download(self, name: str, urls: list[str], subfolder: str = "", version: str = "", license: str = "",
                       notes: str = "") -> dict:
        """Download URLs into the asset cache folder `<source>/<name>` (see AssetCache.download)."""
        return AssetCache(render_config().asset_cache).download(name, urls, subfolder, version, license, notes)

    def contact_sheet(self, images: list[Path], name: str = "contact_sheet", columns: int = 4, thumb_width: int = 400) -> Path:
        """Labeled thumbnail grid for reviewing many photos or renders at once.

        Args:
            images: Images in reading order; each thumbnail is labeled with its file name.
            name: Output image stem.
            columns: Thumbnails per row.
            thumb_width: Thumbnail width in pixels.

        Returns:
            Path of the saved PNG.
        """
        thumbs = []
        for path in images:
            image = Image.open(path).convert("RGB")
            image = image.resize((thumb_width, int(image.height * thumb_width / image.width)))
            ImageDraw.Draw(image).rectangle((0, 0, thumb_width, 16), fill=(0, 0, 0))
            ImageDraw.Draw(image).text((4, 2), Path(path).name, fill=(255, 255, 255))
            thumbs.append(image)
        row_height = max(t.height for t in thumbs)
        rows = (len(thumbs) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * (thumb_width + 4), rows * (row_height + 4)), (255, 255, 255))
        for k, thumb in enumerate(thumbs):
            sheet.paste(thumb, ((k % columns) * (thumb_width + 4), (k // columns) * (row_height + 4)))
        path = self.output / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
        return path

