"""Fetch aerial photographs and resample them onto the local frame.

The photographs are USDA NAIP orthoimagery served by the USGS National Map. They are in
the public domain and have a resolution of 0.3 to 0.6 m. The output covers the same
north-up local rectangle as `render.camera.top_down_camera`, so renders and photographs
overlay pixel for pixel.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from reality_builder.geo.frame import LocalFrame

EXPORT_URL = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
MAX_PIXELS = 4096  # largest source image side the service is asked for


def fetch_aerial(
    frame: LocalFrame,
    center_xy: tuple[float, float],
    width_meters: float,
    height_meters: float,
    pixels_per_meter: float,
    cache_dir: Path,
) -> Image.Image:
    """North-up aerial image of a local rectangle at the given resolution.

    The service returns a WGS84 image of the rectangle's bounding box (cached by
    request); each output pixel center is converted to lon/lat and sampled from it
    bilinearly, so the result is exactly aligned with the local frame.

        output pixel (row, column) --> local (x, y) --> (lon, lat) --> source pixel

    Args:
        frame: Local frame of the world.
        center_xy: Rectangle center in local meters.
        width_meters: East-west extent in meters.
        height_meters: North-south extent in meters.
        pixels_per_meter: Output resolution.
        cache_dir: Directory for downloaded source images.

    Returns:
        RGB image, row 0 at the north edge.
    """
    width = int(round(width_meters * pixels_per_meter))
    height = int(round(height_meters * pixels_per_meter))
    cx, cy = center_xy
    xs = cx - width_meters / 2 + (np.arange(width) + 0.5) / pixels_per_meter
    ys = cy + height_meters / 2 - (np.arange(height) + 0.5) / pixels_per_meter
    grid_x, grid_y = np.meshgrid(xs, ys)
    lonlat = frame.to_lonlat(grid_x, grid_y)
    margin = 2.0 / pixels_per_meter / 111_000.0
    west, south = lonlat[..., 0].min() - margin, lonlat[..., 1].min() - margin
    east, north = lonlat[..., 0].max() + margin, lonlat[..., 1].max() + margin
    # The service returns pixels that are square in degrees: it extends the box if the image has other proportions.
    aspect = (north - south) / (east - west)
    source_width = int(min(1.1 * max(width, height / aspect) + 8, MAX_PIXELS, MAX_PIXELS / aspect))
    source_height = int(round(source_width * aspect))
    params = {
        "bbox": f"{west},{south},{east},{north}", "bboxSR": 4326, "imageSR": 4326,
        "size": f"{source_width},{source_height}", "format": "png", "interpolation": "RSP_BilinearInterpolation", "f": "image",
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{hashlib.sha256(repr(sorted(params.items())).encode()).hexdigest()[:16]}.png"
    if not cache_path.exists():
        response = requests.get(EXPORT_URL, params=params, timeout=120)
        response.raise_for_status()
        Image.open(io.BytesIO(response.content)).convert("RGB").save(cache_path)
    source = np.asarray(Image.open(cache_path).convert("RGB"), dtype=np.float32)
    rows, columns = source.shape[:2]
    fx = (lonlat[..., 0] - west) / (east - west) * columns - 0.5
    fy = (north - lonlat[..., 1]) / (north - south) * rows - 0.5
    i = np.clip(np.floor(fx).astype(int), 0, columns - 2)
    j = np.clip(np.floor(fy).astype(int), 0, rows - 2)
    u, v = np.clip(fx - i, 0, 1)[..., None], np.clip(fy - j, 0, 1)[..., None]
    image = (1 - v) * ((1 - u) * source[j, i] + u * source[j, i + 1]) + v * ((1 - u) * source[j + 1, i] + u * source[j + 1, i + 1])
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
