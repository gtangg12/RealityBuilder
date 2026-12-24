"""Test bilinear height lookup, missing data, and saving and loading of the elevation grid."""

import numpy as np

from reality_builder.geo.elevation.grid import ElevationGrid


def plane_grid():
    xs, ys = np.meshgrid(np.arange(5) * 2.0, np.arange(4) * 2.0)
    return ElevationGrid(10.0, 20.0, 2.0, 1.0 + 0.1 * xs - 0.05 * ys)


def test_bilinear_is_exact_on_a_plane():
    grid = plane_grid()
    x, y = np.array([10.0, 13.3, 17.9]), np.array([20.0, 21.7, 25.5])
    assert np.allclose(grid.height(x, y), 1.0 + 0.1 * (x - 10.0) - 0.05 * (y - 20.0))


def test_outside_is_nan():
    grid = plane_grid()
    assert np.isnan(grid.height(9.9, 21.0)) and np.isnan(grid.height(12.0, 26.1))


def test_unknown_node_propagates_nan():
    grid = plane_grid()
    grid.heights[1, 1] = np.nan
    assert np.isnan(grid.height(12.5, 22.5)) and np.isfinite(grid.height(17.0, 25.0))


def test_save_load(tmp_path):
    grid = plane_grid()
    grid.save(tmp_path / "map_elevation.npz")
    loaded = ElevationGrid.load(tmp_path / "map_elevation.npz")
    assert loaded.x0 == grid.x0 and np.array_equal(loaded.heights, grid.heights)
