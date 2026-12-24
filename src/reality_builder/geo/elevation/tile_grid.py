"""Create a tile's elevation grid by sampling 3DEP heights onto the regional lattice."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reality_builder.geo import geohash
from reality_builder.geo.frame import LocalFrame
from reality_builder.geo.elevation.grid import ElevationGrid
from reality_builder.geo.elevation.usgs import CHUNK_PRECISION, fetch_dem_chunk, sample_dem


def build_tile_elevation(tile: str, frame: LocalFrame, cell_size: float, cache_dir: Path) -> ElevationGrid | None:
    """Heights for every lattice node covering a tile plus a one-node margin.

    Node positions are multiples of cell_size from the world origin, so every tile
    samples the same nodes (see ElevationGrid). Each node is sampled from the DEM chunk
    that contains it, which keeps a node's height independent of which tile asked.

    Args:
        tile: Geohash.
        frame: Local frame of the world.
        cell_size: Lattice spacing in meters.
        cache_dir: DEM chunk cache.

    Returns:
        The tile's grid, or None if 3DEP has no data there.
    """
    west, south, east, north = geohash.bounds(tile)
    corners = frame.to_local(np.array([west, east, east, west]), np.array([south, south, north, north]))
    i0 = int(np.floor(corners[:, 0].min() / cell_size)) - 1
    i1 = int(np.ceil(corners[:, 0].max() / cell_size)) + 1
    j0 = int(np.floor(corners[:, 1].min() / cell_size)) - 1
    j1 = int(np.ceil(corners[:, 1].max() / cell_size)) + 1
    grid = ElevationGrid(i0 * cell_size, j0 * cell_size, cell_size, np.full((j1 - j0 + 1, i1 - i0 + 1), np.nan))
    x, y = grid.node_coordinates
    lonlat = frame.to_lonlat(x, y)
    chunks = np.vectorize(lambda lon, lat: geohash.encode(lon, lat, CHUNK_PRECISION))(lonlat[..., 0], lonlat[..., 1])
    heights = np.full(x.shape, np.nan)
    for chunk in np.unique(chunks):
        try:
            data = fetch_dem_chunk(str(chunk), cache_dir)
        except Exception as error:  # noqa: BLE001 - missing elevation is a normal outcome
            print(f"3DEP unavailable for {chunk}: {error}", file=sys.stderr)
            continue
        mask = chunks == chunk
        heights[mask] = sample_dem(data, lonlat[..., 0][mask], lonlat[..., 1][mask])
    if not np.isfinite(heights).any():
        return None
    grid.heights = heights.astype(np.float32)
    return grid


def write_elevation_preview(grid: ElevationGrid, corners: np.ndarray, path: Path, title: str) -> None:
    """Write a shaded relief preview (`map_elevation.png`); unknown heights are gray.

    Args:
        grid: The tile's elevation grid.
        corners: Tile corners in local meters with shape (4, 2), drawn as the outline.
        path: PNG to write.
        title: Plot title, usually the geohash.
    """
    heights = grid.heights.astype(np.float64)
    gy, gx = np.gradient(np.nan_to_num(heights, nan=np.nanmean(heights)), grid.cell_size)
    shade = np.clip(0.6 + 0.4 * (-gx - gy) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
    rows, columns = heights.shape
    extent = (grid.x0, grid.x0 + (columns - 1) * grid.cell_size, grid.y0, grid.y0 + (rows - 1) * grid.cell_size)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    ax.set_facecolor("#9e9e9e")
    image = ax.imshow(np.ma.masked_invalid(heights), origin="lower", extent=extent, cmap="terrain")
    ax.imshow(np.ma.masked_array(shade, ~np.isfinite(heights)), origin="lower", extent=extent, cmap="gray", alpha=0.25)
    ring = np.vstack([corners, corners[:1]])
    ax.plot(ring[:, 0], ring[:, 1], color="black", linewidth=1.2)
    fig.colorbar(image, ax=ax, shrink=0.8, label="height (m)")
    ax.set_title(f"{title}  {grid.cell_size:g} m lattice", fontsize=9)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
