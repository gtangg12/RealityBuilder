"""Define pinhole and orthographic cameras in the regional frame.

A camera's pose is a 4x4 camera-to-world matrix that uses OpenCV axes: x points right in
the image, y points down, and z points forward into the scene. This module depends only on
numpy, so Blender's bundled Python can import it.

The camera axes and image coordinates relate as follows:

          z (forward, into the scene)
         /
        o-----> x (right)          pixel (u, v): u = column to the right,
        |                          v = row downward, (0, 0) at the top-left
        v
        y (down)

    pose = [ R  t ]   the columns of R are the camera x, y and z axes in world coordinates
           [ 0  1 ]   t is the camera center in world (local) meters
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """A render view.

    Attributes:
        name: Output image stem.
        pose: Camera-to-world transform with shape (4, 4), OpenCV axes.
        intrinsics: Pinhole matrix K with shape (3, 3) in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
        orthographic_width: If set, render orthographically with this many meters across the image width.
    """

    name: str
    pose: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int
    orthographic_width: float | None = None

    def to_dict(self) -> dict:
        """JSON-serializable form, as written into render job files."""
        return {
            "name": self.name,
            "pose": np.asarray(self.pose).tolist(),
            "intrinsics": np.asarray(self.intrinsics).tolist(),
            "width": self.width,
            "height": self.height,
            "orthographic_width": self.orthographic_width,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Camera":
        """Inverse of to_dict."""
        return cls(
            data["name"], np.array(data["pose"], dtype=np.float64), np.array(data["intrinsics"], dtype=np.float64),
            int(data["width"]), int(data["height"]), data.get("orthographic_width"),
        )


def look_at(eye, target) -> np.ndarray:
    """Camera-to-world pose (OpenCV axes) at eye looking toward target.

    The image is level: camera x is horizontal (forward x up). Looking straight up or
    down, world +y is used as the up hint instead.

    Args:
        eye: Camera center in local meters.
        target: Point the optical axis passes through.

    Returns:
        Pose with shape (4, 4).
    """
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, (0.0, 0.0, 1.0)))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    if abs(np.dot(forward, up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, down, forward, eye
    return pose


def intrinsics_from_fov(width: int, height: int, horizontal_fov_degrees: float) -> np.ndarray:
    """Pinhole K with square pixels and a centered principal point.

            [ f  0  w/2 ]
        K = [ 0  f  h/2 ]     f = (w / 2) / tan(fov / 2)
            [ 0  0   1  ]

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_fov_degrees: Field of view across the image width.

    Returns:
        K with shape (3, 3).
    """
    focal = 0.5 * width / np.tan(0.5 * np.radians(horizontal_fov_degrees))
    return np.array([[focal, 0.0, 0.5 * width], [0.0, focal, 0.5 * height], [0.0, 0.0, 1.0]])


def perspective_camera(name: str, eye, target, width: int = 1280, height: int = 720, fov_degrees: float = 70.0) -> Camera:
    """Pinhole camera at eye looking at target (see look_at), with a horizontal field of view in degrees."""
    return Camera(name, look_at(eye, target), intrinsics_from_fov(width, height, fov_degrees), width, height)


def top_down_camera(name: str, center_xy, width_meters: float, height_meters: float, pixels_per_meter: float = 8.0,
                    altitude: float = 300.0) -> Camera:
    """Orthographic view looking straight down; image up is north.

    The image matches imagery_aerial.fetch_aerial over the same rectangle pixel for pixel.

    Args:
        name: Output image stem.
        center_xy: Rectangle center in local meters.
        width_meters: Extent across the image width.
        height_meters: Extent across the image height.
        pixels_per_meter: Output resolution.
        altitude: Camera height in meters (only needs to clear the scene).

    Returns:
        Orthographic camera.
    """
    width = int(round(width_meters * pixels_per_meter))
    height = int(round(height_meters * pixels_per_meter))
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = [center_xy[0], center_xy[1], altitude]
    return Camera(name, pose, intrinsics_from_fov(width, height, 60.0), width, height, orthographic_width=width_meters)
