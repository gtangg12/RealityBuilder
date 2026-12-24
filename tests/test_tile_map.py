"""Test how synthetic OpenStreetMap features are assigned to tiles and how a boundary crossing is shared."""

import numpy as np
import pytest

from reality_builder.geo import geohash
from reality_builder.geo.frame import LocalFrame
from reality_builder.geo.map.map_data import MapData
from reality_builder.geo.map.osm import OsmData
from reality_builder.geo.map.tile_map import CrossingRegistry, build_tile_maps, parse_meters

WEST, EAST = "9q8yyv4", "9q8yyv5"


def synthetic_osm() -> OsmData:
    """A two-lane street running east across the WEST/EAST boundary, a building and a tree in WEST."""
    w, s, e, n = geohash.bounds(WEST)
    _, _, e2, _ = geohash.bounds(EAST)
    lat = (s + n) / 2
    nodes = {
        1: (w + 0.2 * (e - w), lat, {}),
        2: (e + 0.6 * (e2 - e), lat + 0.1 * (n - s), {}),
        10: (w + 0.3 * (e - w), s + 0.6 * (n - s), {}),
        11: (w + 0.4 * (e - w), s + 0.6 * (n - s), {}),
        12: (w + 0.4 * (e - w), s + 0.7 * (n - s), {}),
        13: (w + 0.3 * (e - w), s + 0.7 * (n - s), {}),
        20: (w + 0.5 * (e - w), s + 0.2 * (n - s), {"natural": "tree"}),
    }
    ways = {
        100: ([1, 2], {"highway": "residential", "name": "Test Street", "lanes": "2"}),
        200: ([10, 11, 12, 13, 10], {"building": "yes", "height": "12 m"}),
    }
    return OsmData(nodes, ways)


def build(tmp_path):
    frame = LocalFrame(-122.4194, 37.7749)
    registry = CrossingRegistry(tmp_path / "crossings.json")
    maps = build_tile_maps(synthetic_osm(), [WEST, EAST], frame, registry)
    for tile, arrays in maps.items():
        np.savez(tmp_path / f"{tile}.npz", **arrays)
    return {tile: MapData.load(tmp_path / f"{tile}.npz") for tile in maps}


def test_boundary_crossing_is_shared(tmp_path):
    maps = build(tmp_path)
    west, east = maps[WEST], maps[EAST]
    assert list(west["crossing_neighbors"]) == [EAST] and list(east["crossing_neighbors"]) == [WEST]
    assert np.array_equal(west["crossing_points"], east["crossing_points"])
    assert west["crossing_headings"][0] == east["crossing_headings"][0]
    # Each road piece ends exactly on the shared crossing point.
    west_end = west.points("road", 0)[-1]
    east_start = east.points("road", 0)[0]
    assert np.array_equal(west_end, east_start)


def test_features_go_to_their_tile(tmp_path):
    maps = build(tmp_path)
    assert maps[WEST].count("building") == 1 and maps[EAST].count("building") == 0
    assert maps[WEST]["building_height"][0] == pytest.approx(12.0)
    assert [str(k) for k in maps[WEST]["point_kinds"]] == ["natural=tree"]


def test_features_list_footprints_and_points(tmp_path):
    west = build(tmp_path)[WEST]
    (building,) = west.features("building")
    assert building["id"] == 200 and building["tags"]["height"] == "12 m" and len(building["points"]) >= 4
    (tree,) = west.features("point")
    assert tree["kind"] == "natural=tree" and tree["points"].shape == (1, 2)
    x, y = tree["points"][0]
    assert west.features("point", (x + 1, y + 1, x + 2, y + 2)) == []


def test_parse_meters_units():
    assert parse_meters("12") == 12.0
    assert parse_meters("2'10\"") == pytest.approx(0.8636, abs=1e-3)
    assert np.isnan(parse_meters(None))
    assert parse_meters("40'") == pytest.approx(12.192)
    assert parse_meters("3.5 m") == 3.5
