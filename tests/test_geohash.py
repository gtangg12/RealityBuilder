"""Test geohash encoding, bounds, neighbors, covers and rings."""

import pytest
from shapely.geometry import box

from reality_builder.geo import geohash


def test_encode_matches_reference():
    assert geohash.encode(10.40744, 57.64911, 11) == "u4pruydqqvj"


def test_bounds_contain_encoded_point():
    lon, lat = -122.3959, 37.7765
    west, south, east, north = geohash.bounds(geohash.encode(lon, lat))
    assert west <= lon < east and south <= lat < north


def test_cell_size_in_san_francisco():
    dlon, dlat = geohash.cell_size(7)
    assert dlon == pytest.approx(360 / 2**18)
    assert dlat == pytest.approx(180 / 2**17)


def test_neighbors_are_the_eight_cells_around():
    tile = "9q8yyv4"
    found = geohash.neighbors(tile)
    assert len(set(found)) == 8 and tile not in found


def test_cover_of_design_doc_bbox():
    assert geohash.cover(box(-122.3969, 37.7757, -122.3950, 37.7772)) == ["9q8yyuc", "9q8yyuf", "9q8yyv1", "9q8yyv4"]


def test_ring_excludes_selection():
    selection = ["9q8yyuc", "9q8yyuf", "9q8yyv1", "9q8yyv4"]
    ring = geohash.ring(selection)
    assert len(ring) == 12 and not set(ring) & set(selection)
