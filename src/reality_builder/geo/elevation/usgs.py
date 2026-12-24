"""Download digital elevation model (DEM) data from the USGS 3D Elevation Program (3DEP).

The 3DEP dynamic image service combines the best available bare-earth elevation data into
one mosaic. It uses 1 m lidar where lidar has been flown and 1/3 arc-second data elsewhere.
Downloads happen in fixed chunks, one per six-character geohash. Every tile therefore
samples identical source pixels, no matter which pull created it.
"""

import io
import time
from pathlib import Path

import numpy as np
import requests
import tifffile

from reality_builder.geo import geohash

EXPORT_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
CHUNK_PRECISION = 6  # one chunk is about 970 m x 610 m in SF
PIXEL_METERS = 1.0
# Extra pixels around each chunk so bilinear sampling at its edge has neighbors.
MARGIN_PIXELS = 8
# The service marks missing data with large negative values.
NODATA_BELOW = -1000.0
# The service fails now and then; a tile created without terrain keeps none, so retry with backoff.
DOWNLOAD_ATTEMPTS = 3


def fetch_dem_chunk(chunk: str, cache_dir: Path) -> dict:
    """Download (or load from cache) the DEM covering a six-character geohash.

    The request asks for 1 m pixels in WGS84 over the chunk plus MARGIN_PIXELS.

    Args:
        chunk: Six-character geohash.
        cache_dir: Directory holding `<chunk>.npz` downloads.

    Returns:
        Dictionary with `heights` (rows, columns) float32 meters (NaN for no data, row 0 at
        the north edge) and `extent` (west, south, east, north) of the pixel edges.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{chunk}.npz"
    if cache_path.exists():
        with np.load(cache_path) as data:
            return {"heights": data["heights"], "extent": tuple(data["extent"])}

    west, south, east, north = geohash.bounds(chunk)
    lat = 0.5 * (south + north)
    pixel_lat = PIXEL_METERS / 111_132.0
    pixel_lon = PIXEL_METERS / (111_320.0 * np.cos(np.radians(lat)))
    west, east = west - MARGIN_PIXELS * pixel_lon, east + MARGIN_PIXELS * pixel_lon
    south, north = south - MARGIN_PIXELS * pixel_lat, north + MARGIN_PIXELS * pixel_lat
    width = int(np.ceil((east - west) / pixel_lon))
    height = int(np.ceil((north - south) / pixel_lat))
    params = {
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "json",
    }
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            info, image = export_image(params)
            break
        except (requests.RequestException, RuntimeError):
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    heights = tifffile.imread(io.BytesIO(image)).astype(np.float32)
    if heights.ndim == 3:
        heights = heights[..., 0]
    heights[(heights < NODATA_BELOW) | ~np.isfinite(heights)] = np.nan
    extent = info["extent"]
    extent = (extent["xmin"], extent["ymin"], extent["xmax"], extent["ymax"])
    np.savez_compressed(cache_path, heights=heights, extent=np.array(extent))
    return {"heights": heights, "extent": extent}


def export_image(params: dict) -> tuple[dict, bytes]:
    """Ask the 3DEP service to export an image, then download it.

    Returns:
        The export response (with the image `extent`) and the TIFF bytes.

    Raises:
        requests.RequestException: A request failed.
        RuntimeError: The service answered without an image.
    """
    response = requests.get(EXPORT_URL, params=params, timeout=120)
    response.raise_for_status()
    info = response.json()
    if "href" not in info:
        raise RuntimeError(f"3DEP export failed: {info}")
    image = requests.get(info["href"], timeout=120)
    image.raise_for_status()
    return info, image.content


def sample_dem(chunk_data: dict, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Bilinear sample of a DEM chunk at WGS84 points (pixel-center registration).

    Pixel (row r, column c) represents the height at its center, so a point at a
    pixel's center returns that pixel exactly. Row 0 is the north edge.

    Args:
        chunk_data: Result of fetch_dem_chunk.
        lon: Longitudes in degrees.
        lat: Latitudes in degrees, same shape as lon.

    Returns:
        Heights in meters (NaN where the DEM has no data).
    """
    heights, (west, south, east, north) = chunk_data["heights"], chunk_data["extent"]
    rows, columns = heights.shape
    fx = (lon - west) / (east - west) * columns - 0.5
    fy = (north - lat) / (north - south) * rows - 0.5
    i = np.clip(np.floor(fx).astype(np.int64), 0, columns - 2)
    j = np.clip(np.floor(fy).astype(np.int64), 0, rows - 2)
    u, v = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    top = (1 - u) * heights[j, i] + u * heights[j, i + 1]
    bottom = (1 - u) * heights[j + 1, i] + u * heights[j + 1, i + 1]
    return (1 - v) * top + v * bottom
