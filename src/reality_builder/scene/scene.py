"""Provide Scene, the tiles loaded into one Blender scene, and SceneContext, the API that a tile's
`scene.py` uses to reconstruct the tile. This module runs inside Blender.

SceneContext builds only what follows the terrain: the ground, and surfaces draped over it.
Scene code creates everything else with `bpy`. The route check reads an object's "surface"
property, so scene code sets obj["surface"] = "road" on whatever a car drives on. After a
tile's build(tile) returns, the Blender job moves every object it created into the tile's
collection and renames it `<geohash>:<name>`, so the tile's renders, exports and viewer
picks all include it.
"""

import json
from pathlib import Path

import bpy
import numpy as np
from shapely.geometry import Polygon

from reality_builder.scene.mesh import HeightFunction, draped_surface
from reality_builder.geo import geohash as geohash_module
from reality_builder.geo.map.map_data import MapData
from reality_builder.geo.elevation.grid import ElevationGrid

# Color of the flat "ground" material, used when the scene has not made one of its own.
GROUND_COLOR = "#77736a"


class Scene:
    """All tiles loaded into one Blender scene; tiles can read their neighbors' layers.

    Attributes:
        blender_scene: Blender scene being built.
        tiles: Geohash to {"path", "metadata", "map", "elevation"} for every loaded tile.
        base_height: Median terrain height of the loaded tiles, used where no grid has data.
        asset_cache: The asset cache, or None.
        contexts: Geohash to SceneContext, filled as tiles are built.
    """

    def __init__(self, tile_dirs: list[Path], blender_scene: bpy.types.Scene, asset_cache: Path | None = None):
        self.blender_scene = blender_scene
        self.tiles: dict[str, dict] = {}
        for path in tile_dirs:
            path = Path(path)
            metadata = json.loads((path / "metadata.json").read_text())
            self.tiles[metadata["geohash"]] = {
                "path": path,
                "metadata": metadata,
                "map": MapData.load(path / "map.npz") if (path / "map.npz").exists() else None,
                "elevation": ElevationGrid.load(path / "map_elevation.npz") if (path / "map_elevation.npz").exists() else None,
            }
        known = [t["elevation"].heights for t in self.tiles.values() if t["elevation"] is not None]
        self.base_height = float(np.nanmedian(np.concatenate([h.ravel() for h in known]))) if known else 0.0
        self.asset_cache = asset_cache
        self.contexts: dict[str, "SceneContext"] = {}

    def height(self, x, y) -> np.ndarray:
        """Terrain height from whichever loaded tile grid covers each point.

        Neighboring grids store identical heights where they overlap, so it does not
        matter which grid answers. Points no grid covers get base_height.

        Args:
            x: Local east coordinates in meters.
            y: Local north coordinates in meters, broadcastable with x.

        Returns:
            Heights in meters with the broadcast shape of x and y.
        """
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        result = np.full(np.broadcast(x, y).shape, np.nan)
        for tile in self.tiles.values():
            if tile["elevation"] is None:
                continue
            missing = np.isnan(result)
            if not missing.any():
                break
            result[missing] = tile["elevation"].height(np.broadcast_to(x, result.shape)[missing], np.broadcast_to(y, result.shape)[missing])
        return np.where(np.isnan(result), self.base_height, result)


class SceneContext:
    """Reconstruction API for one tile: the `tile` argument of `scene.py`'s build(tile).

    Attributes:
        geohash: Tile geohash.
        map: The tile's MapData (OSM roads, buildings, points) or None.
        elevation: The tile's ElevationGrid or None.
        corners: Tile corners (SW, SE, NE, NW) in local meters with shape (4, 2).
        polygon: Tile boundary as a shapely Polygon.
        collection: Blender collection that holds the tile's objects.
        asset_cache: Folder of downloaded files that scene code loads (textures, models, ...),
            one folder per asset at <source>/<name>, shared by every agent and world; None if
            the render has no asset cache.
    """

    def __init__(self, scene: Scene, geohash: str):
        self.scene = scene
        self.geohash = geohash
        data = scene.tiles[geohash]
        self.path = data["path"]
        self.metadata = data["metadata"]
        self.map: MapData | None = data["map"]
        self.elevation: ElevationGrid | None = data["elevation"]
        if self.map is not None:
            self.corners = self.map.corners
        else:
            from reality_builder.geo.frame import LocalFrame

            frame = LocalFrame(self.metadata["origin"]["lon"], self.metadata["origin"]["lat"])
            w, s, e, n = self.metadata["bounds"]
            self.corners = frame.to_local(np.array([w, e, e, w]), np.array([s, s, n, n]))
        self.polygon = Polygon(self.corners)
        self.bounds = tuple(self.polygon.bounds)
        self.center = tuple(np.asarray(self.polygon.centroid.coords[0]))
        self.collection = bpy.data.collections.new(f"tile_{geohash}")
        scene.blender_scene.collection.children.link(self.collection)
        self.asset_cache = scene.asset_cache

    # Lookups -------------------------------------------------------------------------------

    def height(self, x, y) -> np.ndarray:
        """Terrain height in meters at local (x, y)."""
        return self.scene.height(x, y)

    def neighbor_maps(self) -> list[MapData]:
        """This tile's map followed by every loaded neighbor's map."""
        names = [self.geohash] + geohash_module.neighbors(self.geohash)
        return [self.scene.tiles[n]["map"] for n in names if n in self.scene.tiles and self.scene.tiles[n]["map"] is not None]

    # Terrain -------------------------------------------------------------------------------

    def build_terrain(self) -> bpy.types.Object:
        """Build the ground under the whole tile from its elevation grid, at the terrain height.

        The ground uses the material named "ground"; if the scene has not made one, a flat
        one is created.

        Returns:
            The ground object.
        """
        return draped_surface("ground", self.polygon, self.height, 0.0, ground_material(), self.collection, "ground")

    def drape(self, name: str, area, offset: float = 0.0, material: bpy.types.Material | None = None, surface: str | None = None,
              height: HeightFunction | None = None) -> bpy.types.Object | None:
        """Cover an area with a surface that follows the terrain, offset meters above it.

        The surface lies on the same 2 m triangle grid as the ground, so a surface draped a few
        millimeters above the ground, or above another draped surface, stays above it everywhere
        instead of crossing it on slopes.

        Args:
            name: Object name.
            area: Shapely Polygon or MultiPolygon in local meters.
            offset: Height above the terrain in meters.
            material: Optional material.
            surface: Optional surface label for the route check, such as "road".
            height: Height function to follow instead of the terrain; takes arrays of x and y.

        Returns:
            The object, or None if the area is empty.
        """
        return draped_surface(name, area, height or self.height, offset, material, self.collection, surface)


def hex_to_linear_rgba(color: str) -> tuple[float, float, float, float]:
    """'#rrggbb' in sRGB to linear RGBA, as Blender color inputs expect."""
    srgb = [int(color.lstrip("#")[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return (*[c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb], 1.0)


def ground_material() -> bpy.types.Material:
    """The material called "ground", or a new flat Principled BSDF one in GROUND_COLOR."""
    material = bpy.data.materials.get("ground")
    if material is None:
        color = hex_to_linear_rgba(GROUND_COLOR)
        material = bpy.data.materials.new("ground")
        material.use_nodes = True
        material.diffuse_color = color
        bsdf = material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.9
    return material
