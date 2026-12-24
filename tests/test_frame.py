"""Test the local frame's axes, scale and round trips around the San Francisco origin."""

import numpy as np
import pytest

from reality_builder.geo.frame import LocalFrame


def test_origin_is_zero():
    frame = LocalFrame(-122.4194, 37.7749)
    assert np.allclose(frame.to_local(-122.4194, 37.7749), [0.0, 0.0], atol=1e-6)


def test_axes_point_east_and_north():
    frame = LocalFrame(-122.4194, 37.7749)
    x, y = frame.to_local(-122.4094, 37.7749)
    assert x == pytest.approx(880.4, abs=1.0) and abs(y) < 0.2
    x, y = frame.to_local(-122.4194, 37.7849)
    assert y == pytest.approx(1110.0, abs=2.0) and abs(x) < 1e-6
