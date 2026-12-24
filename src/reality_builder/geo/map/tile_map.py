"""Split OpenStreetMap features into geohash tiles and write each tile's `map.npz` and `map.png`.

Features are assigned to tiles by three rules:

    polylines (road, curb, rail)   They are cut at every tile edge, and each piece goes to
                                   the tile that contains it.
    polygons (building, area)      They are kept whole. The tile that contains a polygon's
                                   representative point owns it, and other tiles that the
                                   polygon overlaps list it as a reference.
    points                         Each point goes to the tile that contains it.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon, box

from reality_builder.geo import geohash
from reality_builder.geo.frame import LocalFrame
from reality_builder.geo.map.map_data import POLYGON_KINDS, POLYLINE_KINDS, VEHICLE_CLASSES, MapData, csr
from reality_builder.geo.map.osm import OsmData

RAIL_TYPES = {"rail", "light_rail", "tram", "subway", "narrow_gauge", "monorail"}
# Highway values that are surfaces rather than centerlines when the way is closed and tagged area=yes.
AREA_HIGHWAYS = {"pedestrian", "footway", "service", "platform"}
# Tag keys that make a node a point feature, in priority order: a node tagged both
# natural=tree and barrier=... becomes "natural=tree".
POINT_KEYS =("natural", "highway", "barrier", "amenity", "man_made", "railway", "public_transport")


def parse_meters(value: str | None) -> float:
    """Parse an OSM length such as '12', '12 m', '3.5m', '40 ft', '40\'' or '2\'10"' into meters.

    Args:
        value: OSM tag value; a comma is read as a decimal point.

    Returns:
        Length in meters, or NaN when missing or unparseable.
    """
    if not value:
        return math.nan
    text = value.strip().lower().replace(",", ".")
    feet_inches = re.fullmatch(r"(\d+(?:\.\d+)?)\s*'\s*(?:(\d+(?:\.\d+)?)\s*\")?", text)
    if feet_inches:
        return float(feet_inches.group(1)) * 0.3048 + float(feet_inches.group(2) or 0) * 0.0254
    try:
        if text.endswith("ft"):
            return float(text.removesuffix("ft").strip()) * 0.3048
        return float(text.removesuffix("m").strip())
    except ValueError:
        return math.nan


def parse_number(value: str | None) -> float:
    """Parse an OSM count such as '2' or '2;3' (taking the maximum).

    Args:
        value: OSM tag value such as `lanes` or `building:levels`.

    Returns:
        The largest number in the value, or NaN when there is none.
    """
    if not value:
        return math.nan
    numbers = []
    for part in value.replace(",", ";").split(";"):
        try:
            numbers.append(float(part))
        except ValueError:
            pass
    return max(numbers) if numbers else math.nan


def classify_way(tags: dict, closed: bool) -> str | None:
    """Map element kind of an OSM way.

    Args:
        tags: Way tags.
        closed: Whether the way is a closed ring (first node equals last, at least 4 nodes).

    Returns:
        "building", "area", "road", "curb", "rail", or None for ways the importer skips.
    """
    if closed and ("building" in tags or "building:part" in tags):
        return "building"
    is_area = closed and (
        "area:highway" in tags
        or (tags.get("area") == "yes" and tags.get("highway") in AREA_HIGHWAYS)
        or tags.get("railway") == "platform"
        or tags.get("public_transport") == "platform"
        or tags.get("amenity") == "shelter"
    )
    if is_area:
        return "area"
    if "highway" in tags:
        return "road"
    if tags.get("barrier") == "kerb":
        return "curb"
    if tags.get("railway") in RAIL_TYPES:
        return "rail"
    return None


def point_kind(tags: dict) -> str | None:
    """Point kind "key=value" from the first POINT_KEYS key present, e.g. "highway=street_lamp"; None if none."""
    for key in POINT_KEYS:
        if key in tags:
            return f"{key}={tags[key]}"
    return None


class CrossingRegistry:
    """Persistent table of tile-boundary crossings, so each one is computed exactly once.

    A key names the way, the segment's two OSM nodes and the grid line it crosses. Both
    tiles on either side of the line read the same stored position and heading.

    Tiles are often created at different times (a later pull adds a neighbor). Without
    the registry, floating-point differences between the two computations could leave
    the two road pieces a hair apart at the boundary.

    Attributes:
        path: JSON file in the world cache.
        table: Key to [lon, lat, heading].
    """

    def __init__(self, path: Path):
        self.path = path
        self.table = json.loads(path.read_text()) if path.exists() else {}

    def lookup(self, key: str, compute) -> tuple[float, float, float]:
        """Stored crossing for a key, computing and storing it on first use.

        Args:
            key: "<way>:<node a>:<node b>:<x|y><grid line>".
            compute: Callable returning (lon, lat, heading) when the key is new.

        Returns:
            (lon, lat, heading in radians counter-clockwise from east).
        """
        if key not in self.table:
            self.table[key] = list(compute())
        return tuple(self.table[key])

    def save(self):
        """Write the table back to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.table, sort_keys=True))


def cell_index(lon: float, lat: float, dlon: float, dlat: float) -> tuple[int, int]:
    """Integer (column, row) of the geohash cell containing a point, given the cell size in degrees."""
    return math.floor((lon + 180.0) / dlon), math.floor((lat + 90.0) / dlat)


def split_polyline(
    way_id: int,
    node_ids: list[int],
    lonlat: np.ndarray,
    frame: LocalFrame,
    registry: CrossingRegistry,
    precision: int,
) -> tuple[list[dict], list[dict]]:
    """Split a polyline at geohash grid lines.

    A crossing vertex X is inserted wherever a segment crosses a grid line. It ends
    one piece and starts the next, so both tiles hold the same point:

                  grid line
                      |
          n0 ------ n1 --X-- n2 ------ n3
                      |
          piece in    |    piece in
          cell (i, j) |    cell (i+1, j)
          [n0 n1 X]   |    [X n2 n3]

    A segment crossing several grid lines (or a corner) yields one crossing per line,
    in order along the segment.

    Args:
        way_id: OSM way ID (part of the crossing key).
        node_ids: OSM node IDs of the vertices.
        lonlat: Vertices in WGS84 degrees with shape (vertices, 2).
        frame: Local frame, used for crossing headings in meters.
        registry: Shared crossing table.
        precision: Geohash precision of the tile grid.

    Returns:
        pieces: Dictionaries with the tile index `cell`, `lonlat` vertices and `node_ids`
            (-1 for inserted crossing vertices).
        crossings: Dictionaries with `lonlat`, `heading` (radians counter-clockwise from
            east, along the way) and the two cells it separates.
    """
    dlon, dlat = geohash.cell_size(precision)
    cell = cell_index(*lonlat[0], dlon, dlat)
    current = {"cell": cell, "lonlat": [tuple(lonlat[0])], "node_ids": [node_ids[0]]}
    pieces, crossings = [], []
    for k in range(len(lonlat) - 1):
        a, b = lonlat[k], lonlat[k + 1]
        # Grid lines strictly after a and up to b, as (fraction along a->b, axis, line index).
        events = []
        for axis, origin, step in ((0, -180.0, dlon), (1, -90.0, dlat)):
            lo, hi = sorted((a[axis], b[axis]))
            first, last = math.floor((lo - origin) / step) + 1, math.floor((hi - origin) / step)
            for line in range(first, last + 1):
                value = origin + line * step
                if b[axis] != a[axis] and lo < value <= hi:
                    events.append(((value - a[axis]) / (b[axis] - a[axis]), axis, line))
        for t, axis, line in sorted(events):

            def compute(t=t):
                """(lon, lat, heading) of the crossing at fraction t of the segment; run only for new keys."""
                point = a + t * (b - a)
                xy = frame.to_local(np.array([a[0], b[0]]), np.array([a[1], b[1]]))
                heading = math.atan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0])
                return float(point[0]), float(point[1]), heading

            key = f"{way_id}:{node_ids[k]}:{node_ids[k + 1]}:{'xy'[axis]}{line}"
            lon, lat, heading = registry.lookup(key, compute)
            current["lonlat"].append((lon, lat))
            current["node_ids"].append(-1)
            pieces.append(current)
            # Grid line `line` is the west/south edge of cell `line`, so moving in the
            # negative direction enters cell `line - 1`.
            next_cell = list(cell)
            next_cell[axis] = line if b[axis] > a[axis] else line - 1
            next_cell = tuple(next_cell)
            crossings.append({"lonlat": (lon, lat), "heading": heading, "cells": (cell, next_cell), "way_id": way_id})
            cell = next_cell
            current = {"cell": cell, "lonlat": [(lon, lat)], "node_ids": [-1]}
        current["lonlat"].append(tuple(b))
        current["node_ids"].append(node_ids[k + 1])
    pieces.append(current)
    return [p for p in pieces if len(p["lonlat"]) >= 2], crossings


def building_heights(tags: dict) -> tuple[float, float, float]:
    """Vertical extent of a building from its OSM tags.

    `min_height` falls back to `building:min_level` x 3.5 m when only levels are mapped.

    Args:
        tags: Building or building:part tags.

    Returns:
        (height in meters, min_height in meters, levels), each NaN where unknown.
    """
    height = parse_meters(tags.get("height"))
    levels = parse_number(tags.get("building:levels"))
    min_height = parse_meters(tags.get("min_height"))
    if math.isnan(min_height):
        min_level = parse_number(tags.get("building:min_level"))
        min_height = min_level * 3.5 if not math.isnan(min_level) else math.nan
    return height, min_height, levels


def build_tile_maps(osm: OsmData, tiles: list[str], frame: LocalFrame, registry: CrossingRegistry) -> dict[str, dict]:
    """Assign OSM features to tiles (rules in the module docstring).

    Also records, per tile, road junctions (nodes shared by two road ways, or used
    three times) and the road crossings on its edges with the neighbor on the other side.

    Args:
        osm: Download covering the tiles plus a margin.
        tiles: Geohashes to build, all of the same precision.
        frame: Local frame of the world.
        registry: Shared crossing table; the caller saves it.

    Returns:
        Tile geohash to the arrays of its `map.npz`.
    """
    precision = len(tiles[0])
    dlon, dlat = geohash.cell_size(precision)
    index_to_tile = {geohash.decode_index(t): t for t in tiles}
    tile_boxes = {t: box(*geohash.bounds(t)) for t in tiles}
    collected = {t: defaultdict(list) for t in tiles}

    # Road ways through each node and how often roads pass it: a node on two ways, or
    # visited three times by one way (a loop), is a junction.
    road_node_use = defaultdict(set)
    road_node_count = defaultdict(int)
    for way_id, (refs, tags) in osm.ways.items():
        if classify_way(tags, refs[0] == refs[-1] and len(refs) > 3) == "road":
            for ref in refs:
                road_node_use[ref].add(way_id)
                road_node_count[ref] += 1

    for way_id in sorted(osm.ways):
        refs, tags = osm.ways[way_id]
        refs = [r for r in refs if r in osm.nodes]
        if len(refs) < 2:
            continue
        closed = refs[0] == refs[-1] and len(refs) > 3
        kind = classify_way(tags, closed)
        if kind is None:
            continue
        lonlat = np.array([osm.nodes[r][:2] for r in refs], dtype=np.float64)

        if kind in POLYLINE_KINDS:
            pieces, crossings = split_polyline(way_id, refs, lonlat, frame, registry, precision)
            for piece in pieces:
                tile = index_to_tile.get(piece["cell"])
                if tile is None:
                    continue
                ll = np.array(piece["lonlat"])
                collected[tile][kind].append((way_id, frame.to_local(ll[:, 0], ll[:, 1]), piece["node_ids"], tags))
            # Both tiles of a road crossing record it, each naming the other as the neighbor.
            if kind == "road":
                for crossing in crossings:
                    for side, other in ((0, 1), (1, 0)):
                        tile = index_to_tile.get(crossing["cells"][side])
                        if tile is None:
                            continue
                        neighbor = geohash.encode_index(*crossing["cells"][other], precision)
                        xy = frame.to_local(*crossing["lonlat"])
                        collected[tile]["crossing"].append((way_id, xy, crossing["heading"], neighbor))
        else:
            polygon = Polygon(lonlat)
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            if polygon.is_empty:
                continue
            # A representative point is always inside the polygon (a centroid may not be).
            anchor = polygon.representative_point()
            owner =index_to_tile.get(cell_index(anchor.x, anchor.y, dlon, dlat))
            ring = lonlat[:-1]
            if owner is not None:
                collected[owner][kind].append((way_id, frame.to_local(ring[:, 0], ring[:, 1]), None, tags))
            for tile, tile_box in tile_boxes.items():
                if tile != owner and polygon.intersection(tile_box).area > 0:
                    collected[tile][f"{kind}_reference"].append(way_id)

    for node_id in sorted(osm.nodes):
        lon, lat, tags = osm.nodes[node_id]
        tile = index_to_tile.get(cell_index(lon, lat, dlon, dlat))
        if tile is None:
            continue
        kind = point_kind(tags)
        if kind is not None:
            collected[tile]["point"].append((node_id, frame.to_local(lon, lat), kind, tags))
        if len(road_node_use.get(node_id, ())) >= 2 or road_node_count.get(node_id, 0) >= 3:
            collected[tile]["junction"].append((node_id, frame.to_local(lon, lat), sorted(road_node_use[node_id])))

    return {tile: pack_tile(tile, collected[tile], frame) for tile in tiles}


def pack_tile(tile: str, items: dict, frame: LocalFrame) -> dict:
    """Pack one tile's collected features into the arrays of `map.npz` (format in map_data).

    Args:
        tile: Geohash.
        items: Collected features by kind, as built by build_tile_maps.
        frame: Local frame of the world.

    Returns:
        Array name to numpy array.
    """
    west, south, east, north = geohash.bounds(tile)
    corners = frame.to_local(np.array([west, east, east, west]), np.array([south, south, north, north]))
    arrays = {"tile_geohash": np.array(tile), "tile_corners": corners}

    for kind in POLYLINE_KINDS + POLYGON_KINDS:
        elements = items[kind]
        arrays[f"{kind}_ids"] = np.array([e[0] for e in elements], dtype=np.int64)
        arrays[f"{kind}_offsets"], arrays[f"{kind}_points"] = csr([e[1] for e in elements])
        arrays[f"{kind}_tags"] = np.array([json.dumps(e[3], sort_keys=True) for e in elements], dtype=str)
        if kind in POLYLINE_KINDS:
            arrays[f"{kind}_node_ids"] = np.array([n for e in elements for n in e[2]], dtype=np.int64)
    for kind in POLYGON_KINDS:
        arrays[f"{kind}_reference_ids"] = np.array(sorted(set(items[f"{kind}_reference"])), dtype=np.int64)

    roads = items["road"]
    arrays["road_highway"] = np.array([e[3].get("highway", "") for e in roads], dtype=str)
    arrays["road_name"] = np.array([e[3].get("name", "") for e in roads], dtype=str)
    arrays["road_lanes"] = np.array([parse_number(e[3].get("lanes")) for e in roads], dtype=np.float64)
    arrays["road_width"] = np.array([parse_meters(e[3].get("width")) for e in roads], dtype=np.float64)
    arrays["road_oneway"] = np.array([e[3].get("oneway") in ("yes", "1", "true", "-1") for e in roads], dtype=bool)
    arrays["road_bridge"] = np.array([e[3].get("bridge", "no") != "no" for e in roads], dtype=bool)
    layers = [parse_number(e[3].get("layer")) for e in roads]
    arrays["road_layer"] = np.array([0 if math.isnan(layer) else int(layer) for layer in layers], dtype=np.int64)

    heights = [building_heights(e[3]) for e in items["building"]]
    arrays["building_height"] = np.array([h[0] for h in heights], dtype=np.float64)
    arrays["building_min_height"] = np.array([h[1] for h in heights], dtype=np.float64)
    arrays["building_levels"] = np.array([h[2] for h in heights], dtype=np.float64)

    junctions = items["junction"]
    arrays["junction_node_ids"] = np.array([j[0] for j in junctions], dtype=np.int64)
    arrays["junction_points"] = np.array([j[1] for j in junctions], dtype=np.float64).reshape(-1, 2)
    arrays["junction_offsets"] = np.concatenate([[0], np.cumsum([len(j[2]) for j in junctions])]).astype(np.int64)
    arrays["junction_road_ids"] = np.array([r for j in junctions for r in j[2]], dtype=np.int64)

    crossings = items["crossing"]
    arrays["crossing_road_ids"] = np.array([c[0] for c in crossings], dtype=np.int64)
    arrays["crossing_points"] = np.array([c[1] for c in crossings], dtype=np.float64).reshape(-1, 2)
    arrays["crossing_headings"] = np.array([c[2] for c in crossings], dtype=np.float64)
    arrays["crossing_neighbors"] = np.array([c[3] for c in crossings], dtype=str)

    points = items["point"]
    arrays["point_ids"] = np.array([p[0] for p in points], dtype=np.int64)
    arrays["point_points"] = np.array([p[1] for p in points], dtype=np.float64).reshape(-1, 2)
    arrays["point_kinds"] = np.array([p[2] for p in points], dtype=str)
    arrays["point_tags"] = np.array([json.dumps(p[3], sort_keys=True) for p in points], dtype=str)
    return arrays


def map_stats(arrays: dict) -> dict:
    """Feature counts of one tile for metadata.json; roads count OSM ways, not pieces."""
    return {
        "roads": int(len(set(arrays["road_ids"].tolist()))),
        "vehicle_roads": int(len({r for r, h in zip(arrays["road_ids"].tolist(), arrays["road_highway"]) if h in VEHICLE_CLASSES})),
        "junctions": int(len(arrays["junction_node_ids"])),
        "crossings": int(len(arrays["crossing_points"])),
        "buildings": int(len(arrays["building_ids"])),
        "building_references": int(len(arrays["building_reference_ids"])),
        "areas": int(len(arrays["area_ids"])),
        "curbs": int(len(arrays["curb_ids"])),
        "rails": int(len(arrays["rail_ids"])),
        "points": int(len(arrays["point_ids"])),
    }


def write_map_preview(map_data: MapData, path: Path, size_pixels: int = 800) -> None:
    """Render a top-down road map preview of one tile (`map.png`).

    Road centerlines are yellow for vehicle roads and blue for paths. Curbs are red,
    rails dotted, junctions blue dots, boundary crossings red crosses and trees green dots.

    Args:
        map_data: The tile's map.
        path: PNG to write.
        size_pixels: Image width and height in pixels.
    """
    corners = map_data.corners
    fig, ax = plt.subplots(figsize=(size_pixels / 100, size_pixels / 100), dpi=100)
    for k in range(map_data.count("building")):
        ring = map_data.points("building", k)
        ax.fill(ring[:, 0], ring[:, 1], color="#c9c2b8", edgecolor="#8a8178", linewidth=0.6, zorder=1)
    for k in range(map_data.count("area")):
        ring = map_data.points("area", k)
        ax.fill(ring[:, 0], ring[:, 1], color="#e8e2d0", edgecolor="#b5a98a", linewidth=0.5, zorder=0)
    for road in map_data.roads():
        vehicle = road["highway"] in VEHICLE_CLASSES
        ax.plot(*road["points"].T, color="#e0a800" if vehicle else "#6f8fb0", linewidth=2.4 if vehicle else 1.2, zorder=3)
    for kind, color in (("curb", "#d9534f"), ("rail", "#444444")):
        for k in range(map_data.count(kind)):
            line = map_data.points(kind, k)
            ax.plot(line[:, 0], line[:, 1], color=color, linewidth=0.9, linestyle=":" if kind == "rail" else "-", zorder=4)
    if len(map_data["junction_points"]):
        ax.scatter(*map_data["junction_points"].T, s=10, color="#1f77b4", zorder=5)
    if len(map_data["crossing_points"]):
        ax.scatter(*map_data["crossing_points"].T, s=18, marker="x", color="#d62728", zorder=5)
    trees = np.array([k == "natural=tree" for k in map_data["point_kinds"]], dtype=bool)
    if trees.any():
        ax.scatter(*map_data["point_points"][trees].T, s=12, color="#3c8d40", zorder=5)
    ring = np.vstack([corners, corners[:1]])
    ax.plot(ring[:, 0], ring[:, 1], color="black", linewidth=1.2, zorder=6)
    margin = 4.0
    ax.set_xlim(corners[:, 0].min() - margin, corners[:, 0].max() + margin)
    ax.set_ylim(corners[:, 1].min() - margin, corners[:, 1].max() + margin)
    ax.set_aspect("equal")
    ax.set_title(f"{map_data['tile_geohash']}  (x east, y north, meters)", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
