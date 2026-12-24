"""Test that aerial images line up with the local frame. The imagery service is replaced by a stand-in."""

import io

import numpy as np
import pytest
from PIL import Image

from reality_builder.geo.frame import LocalFrame
from reality_builder.geo.imagery import imagery_aerial


@pytest.mark.parametrize("width_meters, height_meters", [(100.0, 100.0), (40.0, 160.0)])
def test_aerial_is_aligned_with_the_local_frame(tmp_path, monkeypatch, width_meters, height_meters):
    frame = LocalFrame(-122.4194, 37.7749)
    center = (2130.0, 150.0)

    def export_image(url, params, timeout):
        """Image whose red and green values are local x and y, in meters from the center plus 128.

        Like the real service, it extends the requested box around its center until its pixels are square in degrees.
        """
        west, south, east, north = map(float, params["bbox"].split(","))
        width, height = map(int, params["size"].split(","))
        pixel = max((east - west) / width, (north - south) / height)
        lon = (west + east) / 2 + (np.arange(width) + 0.5 - width / 2) * pixel
        lat = (south + north) / 2 - (np.arange(height) + 0.5 - height / 2) * pixel
        x, y = np.moveaxis(frame.to_local(*np.meshgrid(lon, lat)), -1, 0)
        image = np.stack([128 + (x - center[0]), 128 + (y - center[1]), np.zeros_like(x)], axis=-1)
        content = io.BytesIO()
        Image.fromarray(np.clip(np.round(image), 0, 255).astype(np.uint8)).save(content, "PNG")
        return type("Response", (), {"content": content.getvalue(), "raise_for_status": lambda self: None})()

    monkeypatch.setattr(imagery_aerial.requests, "get", export_image)
    image = np.asarray(imagery_aerial.fetch_aerial(frame, center, width_meters, height_meters, 2.0, tmp_path), dtype=float)
    rows, columns = image.shape[:2]
    assert (columns, rows) == (2 * width_meters, 2 * height_meters)
    x = (np.arange(columns) + 0.5) / 2 - width_meters / 2
    y = height_meters / 2 - (np.arange(rows) + 0.5) / 2
    assert np.abs(image[..., 0] - 128 - x).max() < 1.5
    assert np.abs(image[..., 1] - 128 - y[:, None]).max() < 1.5
