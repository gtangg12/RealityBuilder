"""Define the tile elevation grid (`map_elevation.npz`) and look up heights in it by bilinear interpolation.

This module depends only on numpy, so Blender's bundled Python can import it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ElevationGrid:
    """Heights on a regular east/north lattice in the regional local frame.

    Node (row j, column i) sits at (x0 + i * cell_size, y0 + j * cell_size). Every tile
    uses the same regional lattice, so neighboring tiles share their boundary nodes.

    Tile edges do not follow lattice lines, so each grid covers its tile plus one node
    of margin. Nodes near a boundary (o) are stored in both grids with identical heights,
    which makes the terrain of two tiles meet exactly:

        o---o---o---o---o---o---o
        |   |   | : |   |   |   |
        o---o---o-:-o---o---o---o
        |   |   | : |   |   |   |
        o---o---o-:-o---o---o---o
         tile A   :   tile B          : tile boundary

    Attributes:
        x0: Local x of column 0 in meters.
        y0: Local y of row 0 in meters.
        cell_size: Lattice spacing in meters.
        heights: Heights in meters with shape (rows, columns); NaN where unknown.
    """

    x0: float
    y0: float
    cell_size: float
    heights: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> "ElevationGrid":
        """Read a `map_elevation.npz`."""
        with np.load(path, allow_pickle=False) as data:
            return cls(float(data["x0"]), float(data["y0"]), float(data["cell_size"]), data["heights"])

    def save(self, path: str | Path) -> None:
        """Write a compressed `map_elevation.npz`."""
        np.savez_compressed(path, x0=self.x0, y0=self.y0, cell_size=self.cell_size, heights=self.heights)

    def height(self, x, y) -> np.ndarray:
        """Bilinear height at local (x, y); NaN outside the grid or next to an unknown node.

        With u, v in [0, 1] the fraction of a cell traveled east and north:

            h01 o-----------o h11
                |           |
                |  . (x, y) |  v
                |           |
            h00 o-----------o h10
                      u

            H(x, y) = (1 - v) [(1 - u) h00 + u h10] + v [(1 - u) h01 + u h11]

        Args:
            x: Local east coordinates in meters, scalar or array.
            y: Local north coordinates in meters, same shape as x.

        Returns:
            Heights in meters with the shape of x.
        """
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        fx, fy = (x - self.x0) / self.cell_size, (y - self.y0) / self.cell_size
        rows, columns = self.heights.shape
        i = np.clip(np.floor(fx).astype(np.int64), 0, columns - 2)
        j = np.clip(np.floor(fy).astype(np.int64), 0, rows - 2)
        u, v = fx - i, fy - j
        h00, h10 = self.heights[j, i], self.heights[j, i + 1]
        h01, h11 = self.heights[j + 1, i], self.heights[j + 1, i + 1]
        result = (1 - v) * ((1 - u) * h00 + u * h10) + v * ((1 - u) * h01 + u * h11)
        outside = (fx < 0) | (fy < 0) | (fx > columns - 1) | (fy > rows - 1)
        return np.where(outside, np.nan, result)

    @property
    def node_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Local (x, y) of every node, each with shape (rows, columns)."""
        rows, columns = self.heights.shape
        return np.meshgrid(self.x0 + np.arange(columns) * self.cell_size, self.y0 + np.arange(rows) * self.cell_size)
