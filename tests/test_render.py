"""Test the light and exposure of renders. It runs Blender, and is skipped where Blender is not installed."""

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reality_builder.render.camera import perspective_camera
from reality_builder.render.render import Renderer, render_config


def write_sky(path: Path) -> None:
    """Write a gray 128 x 64 equirectangular HDR image with a small sun 45 degrees above the horizon."""
    pixels = np.full((64, 128, 4), 128, dtype=np.uint8)  # each pixel is red, green, blue and a shared exponent
    pixels[15:17, 100:102, 3] = 134
    path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 64 +X 128\n" + pixels.tobytes())


@pytest.mark.skipif(not Path(render_config().blender).expanduser().exists(), reason="Blender is not installed")
def test_sun_of_the_sky_image_is_at_its_azimuth_and_exposure_is_automatic(tmp_path):
    write_sky(tmp_path / "sky.hdr")
    azimuth = math.radians(215)
    camera = perspective_camera("sun", (0, 0, 0), (math.sin(azimuth), math.cos(azimuth), 1), 160, 120)
    images = []
    for strength in (1, 4):
        renderer = Renderer.from_config(samples=1, sky_image=str(tmp_path / "sky.hdr"), sky_image_strength=strength, sun_azimuth=215)
        path = renderer.render([], [camera], tmp_path / str(strength))["images"][0]
        images.append(np.asarray(Image.open(path).convert("L"), dtype=float))
    rows, columns = np.nonzero(images[0] > images[0].max() - 5)
    assert abs(rows.mean() - 60) < 5 and abs(columns.mean() - 80) < 5
    assert abs(images[0].mean() - images[1].mean()) < 1
