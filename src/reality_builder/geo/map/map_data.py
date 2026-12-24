"""Define the tile road map format (`map.npz`) and load it.

This module depends only on numpy, so Blender's bundled Python can import it.

Polylines and polygons have different numbers of vertices, so they are stored in
compressed sparse row (CSR) form. The array `<kind>_points` holds all vertices of one kind
in local (x, y) meters, one element after another. The array `<kind>_offsets` marks where
each element starts: the vertices of element k are `<kind>_points[offsets[k]:offsets[k + 1]]`.
Free-form OpenStreetMap tags are stored as JSON strings.

For example, two roads with 3 and 2 vertices are stored like this:

    road_offsets = [0, 3, 5]
    road_points  = [p0 p1 p2 | q0 q1]     shape (5, 2)
                    road 0     road 1

Per-element attributes such as `road_ids`, `road_width` and `building_height` are arrays
with one entry per element, in the same order as the elements.

The file holds six kinds of elements. A road is a piece of a highway centerline, clipped at
the tile boundary. When a way crosses a boundary, it is split at a crossing point that is
computed once and shared by both tiles. Curbs, which are mapped kerb lines
(barrier=kerb), and rails, which are railway centerlines, are split in the same way as
roads. An area is a road or platform polygon, and a building is a building footprint. Both
belong to the tile that contains their anchor. Finally, a point is a point feature such as
a tree, lamp, signal, crossing, bollard or bench.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# OSM highway values of roads for vehicles, the roads the route check drives.
VEHICLE_CLASSES = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "living_street", "service", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}
# Building height when OSM has no height tag: levels x LEVEL_HEIGHT, else DEFAULT_BUILDING_HEIGHT.
LEVEL_HEIGHT = 3.6
DEFAULT_BUILDING_HEIGHT = 10.0
POLYLINE_KINDS = ("road", "curb", "rail")
POLYGON_KINDS = ("area", "building")
FEATURE_KINDS = ("curb", "rail", "area", "building", "point")


def has_point_inside(points: np.ndarray, bounds: tuple[float, float, float, float] | None) -> bool:
    """Whether any vertex lies in local (xmin, ymin, xmax, ymax) bounds; True without bounds."""
    if bounds is None:
        return True
    xmin, ymin, xmax, ymax = bounds
    return bool(((points[:, 0] >= xmin) & (points[:, 0] <= xmax) & (points[:, 1] >= ymin) & (points[:, 1] <= ymax)).any())


def csr(items: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length vertex arrays into CSR form (see the module docstring).

    Args:
        items: One array per element, each with shape (vertices, 2).

    Returns:
        (offsets, points): offsets with shape (elements + 1,) and all vertices
        concatenated with shape (total vertices, 2).
    """
    offsets = np.zeros(len(items) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(item) for item in items])
    points = np.concatenate(items).astype(np.float64) if items else np.zeros((0, 2))
    return offsets, points


@dataclass
class MapData:
    """A loaded `map.npz` with accessors for CSR elements.

    Attributes:
        arrays: Every array in the file, keyed by name.
    """

    arrays: dict[str, np.ndarray]

    @classmethod
    def load(cls, path: str | Path) -> "MapData":
        """Read a `map.npz` fully into memory."""
        with np.load(path, allow_pickle=False) as data:
            return cls({key: data[key] for key in data.files})

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    def count(self, kind: str) -> int:
        """Number of elements of a kind, e.g. count("road")."""
        return len(self.arrays[f"{kind}_ids"])

    def points(self, kind: str, index: int) -> np.ndarray:
        """Vertices of one element in local meters with shape (vertices, 2)."""
        offsets = self.arrays[f"{kind}_offsets"]
        return self.arrays[f"{kind}_points"][offsets[index] : offsets[index + 1]]

    def tags(self, kind: str, index: int) -> dict:
        """OSM tags of one element."""
        return json.loads(self.arrays[f"{kind}_tags"][index])

    @property
    def corners(self) -> np.ndarray:
        """Tile corners in local coordinates with shape (4, 2): SW, SE, NE, NW."""
        return self.arrays["tile_corners"]

    def building_height(self, index: int) -> float:
        """Height of one building in meters: its height tag, else levels x LEVEL_HEIGHT, else DEFAULT_BUILDING_HEIGHT."""
        height = float(self.arrays["building_height"][index])
        if np.isfinite(height):
            return height
        levels = float(self.arrays["building_levels"][index])
        return levels * LEVEL_HEIGHT if np.isfinite(levels) else DEFAULT_BUILDING_HEIGHT

    def roads(self, bounds: tuple[float, float, float, float] | None = None) -> list[dict]:
        """Road pieces as dictionaries.

        Args:
            bounds: Optional local (xmin, ymin, xmax, ymax); keeps only pieces with a
                vertex inside it.

        Returns:
            One dict per piece: id, name, highway, lanes and width (from the OSM tags,
            None when untagged), oneway, bridge, layer, points (shape (vertices, 2)) and tags.
        """
        roads = []
        for k in range(self.count("road")):
            points = self.points("road", k)
            if not has_point_inside(points, bounds):
                continue
            lanes, width = float(self.arrays["road_lanes"][k]), float(self.arrays["road_width"][k])
            roads.append(
                {
                    "id": int(self.arrays["road_ids"][k]),
                    "name": str(self.arrays["road_name"][k]),
                    "highway": str(self.arrays["road_highway"][k]),
                    "lanes": lanes if np.isfinite(lanes) else None,
                    "width": width if np.isfinite(width) else None,
                    "oneway": bool(self.arrays["road_oneway"][k]),
                    "bridge": bool(self.arrays["road_bridge"][k]),
                    "layer": int(self.arrays["road_layer"][k]),
                    "points": points,
                    "tags": self.tags("road", k),
                }
            )
        return roads

    def features(self, kind: str, bounds: tuple[float, float, float, float] | None = None) -> list[dict]:
        """Curbs, rails, areas, buildings or points as dictionaries.

        Args:
            kind: One of FEATURE_KINDS.
            bounds: Optional local (xmin, ymin, xmax, ymax); keeps only features with a
                vertex inside it.

        Returns:
            One dict per feature: id, points (shape (vertices, 2); one vertex for a point)
            and tags, and for a point its kind, such as tree, lamp or bench.
        """
        features = []
        for k in range(self.count(kind)):
            points = self.arrays["point_points"][k : k + 1] if kind == "point" else self.points(kind, k)
            if not has_point_inside(points, bounds):
                continue
            feature = {"id": int(self.arrays[f"{kind}_ids"][k]), "points": points, "tags": self.tags(kind, k)}
            if kind == "point":
                feature["kind"] = str(self.arrays["point_kinds"][k])
            features.append(feature)
        return features
