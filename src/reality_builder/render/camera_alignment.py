"""Estimate a photo's camera from correspondences between photo pixels and 3D landmarks.

The agent picks landmarks that it can see in a street photo, such as building corners, and
looks up their local 3D positions. Solving the perspective-n-point problem for these pairs
gives the camera pose, and when the field of view is unknown, it is found by search. With
the camera known, the agent can render the model from the photo's viewpoint and compare
the two images.
"""

import cv2
import numpy as np

from reality_builder.render.camera import intrinsics_from_fov


def align_camera(pixels: np.ndarray, points: np.ndarray, width: int, height: int,
                 fov_degrees: float | None = None) -> dict:
    """Solve for the camera that sees world points at the given pixels.

    Solves PnP for each candidate field of view and keeps the one with the lowest mean
    reprojection error that puts every point in front of the camera.

    Args:
        pixels: Landmark pixel coordinates with shape (points, 2); at least 4 points, or 6
            to also fit the field of view.
        points: Matching local-frame points (x east, y north, z up) with shape (points, 3).
        width: Photo width in pixels.
        height: Photo height in pixels.
        fov_degrees: Horizontal field of view if known; otherwise searched over 25-110 degrees.

    Returns:
        Dictionary with `pose` (camera-to-world, OpenCV axes), `intrinsics`, `fov_degrees`,
        `reprojection_error` per point and `mean_reprojection_error`, in pixels.

    Raises:
        RuntimeError: PnP failed for every candidate field of view.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    candidates = [fov_degrees] if fov_degrees else list(np.arange(25.0, 111.0, 2.5))
    best = None
    for fov in candidates:
        k = intrinsics_from_fov(width, height, fov)
        ok, rvec, tvec = cv2.solvePnP(points, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP if len(points) >= 3 else cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(points, pixels, k, None, rvec, tvec)
        projected, _ = cv2.projectPoints(points, rvec, tvec, k, None)
        errors = np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)
        rotation, _ = cv2.Rodrigues(rvec)
        in_front = (rotation @ points.T + tvec).T[:, 2] > 0
        score = errors.mean() + (1e6 if not in_front.all() else 0.0)
        if best is None or score < best[0]:
            best = (score, fov, k, rotation, tvec, errors)
    if best is None:
        raise RuntimeError("Camera alignment failed; check the correspondences")
    _, fov, k, rotation, tvec, errors = best
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = (-rotation.T @ tvec).ravel()
    return {
        "pose": pose.tolist(),
        "intrinsics": k.tolist(),
        "fov_degrees": float(fov),
        "reprojection_error": [round(float(e), 2) for e in errors],
        "mean_reprojection_error": round(float(errors.mean()), 2),
    }
