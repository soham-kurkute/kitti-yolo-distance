"""Monocular distance estimation from a 2D bounding box.

Idea (from the course brief)
----------------------------
A pixel (u, v) does not tell us the depth of the 3D point it came from.
With the intrinsic matrix K, every pixel defines a *viewing ray* through
the camera centre:

    X(s) = s * K^-1 [u, v, 1]^T ,   s > 0

We use the camera frame as the world frame (R = I, t = 0), so the ray starts
at the origin. KITTI camera axes: x to the right, y DOWN, z forward.

Extra knowledge removes the ambiguity: the camera is mounted 1.65 m above
the road and is aligned with it, so locally the road is the plane

    y = h  (h = 1.65 m)

The point where a car touches the road is the bottom edge of its box. We take
the bottom-centre pixel, cast its ray and intersect it with the road plane:

    r = K^-1 [u, v_bottom, 1]^T
    s = h / r_y           (only valid if r_y > 0, i.e. pixel below the horizon)
    P = s * r             (3D contact point in metres)

The ground-truth distance in the course data is measured in the bird's-eye
view (x-z plane), so we report  d = sqrt(P_x^2 + P_z^2).
"""
from __future__ import annotations

import numpy as np

KITTI_CAMERA_HEIGHT_M = 1.65


def pixel_ray(K: np.ndarray, u: float, v: float) -> np.ndarray:
    """Direction of the viewing ray through pixel (u, v), in camera coordinates."""
    return np.linalg.inv(K) @ np.array([u, v, 1.0])


def ground_point_from_pixel(K: np.ndarray, u: float, v: float,
                            cam_height: float = KITTI_CAMERA_HEIGHT_M) -> np.ndarray | None:
    """Intersect the ray through (u, v) with the road plane y = cam_height.

    Returns the 3D point (x, y, z) in metres, or None when the pixel lies on
    or above the horizon (the ray never hits the road in front of the car).
    """
    r = pixel_ray(K, u, v)
    if r[1] <= 1e-9:
        return None
    s = cam_height / r[1]
    return s * r


def distance_from_box(K: np.ndarray, box_xyxy, cam_height: float = KITTI_CAMERA_HEIGHT_M) -> float:
    """Bird's-eye-view distance (m) to the bottom-centre of a 2D box, NaN if undefined."""
    x1, y1, x2, y2 = box_xyxy
    p = ground_point_from_pixel(K, (x1 + x2) / 2.0, y2, cam_height)
    if p is None:
        return float("nan")
    return float(np.hypot(p[0], p[2]))


def distance_from_box_height(K: np.ndarray, box_xyxy, object_height_m: float = 1.5) -> float:
    """Alternative baseline: similar triangles with an assumed car height.

    d ~ f_y * H_real / h_pixels. Used only for comparison in the report.
    """
    h_px = box_xyxy[3] - box_xyxy[1]
    if h_px <= 0:
        return float("nan")
    return float(K[1, 1] * object_height_m / h_px)


# ---------------------------------------------------------------------------
# Ground-truth distance, following the lecturer's definition
# ---------------------------------------------------------------------------

def bev_box_points(x: float, z: float, length: float, width: float, ry: float) -> np.ndarray:
    """The 4 corners + 4 edge midpoints of a 3D box seen from above (x-z plane).

    KITTI: (x, z) is the box centre on the ground, ry the rotation around the
    camera y axis, `length` along the car's heading and `width` across it.
    """
    c, s = np.cos(ry), np.sin(ry)
    # local box frame: heading along +x_local
    l2, w2 = length / 2.0, width / 2.0
    local = np.array([
        [ l2,  w2], [ l2, -w2], [-l2, -w2], [-l2,  w2],   # corners c1..c4
        [ l2, 0.0], [0.0, -w2], [-l2, 0.0], [0.0,  w2],   # midpoints m1..m4
    ])
    # rotation about y: x' = c*x + s*z ; z' = -s*x + c*z
    xs = c * local[:, 0] + s * local[:, 1] + x
    zs = -s * local[:, 0] + c * local[:, 1] + z
    return np.stack([xs, zs], axis=1)


def gt_distance_from_3d_box(x: float, z: float, length: float, width: float, ry: float,
                            cam_offset_xz=(0.0, 0.0)) -> float:
    """Minimum BEV distance from the camera to the 8 box points (course definition)."""
    pts = bev_box_points(x, z, length, width, ry)
    pts = pts + np.asarray(cam_offset_xz)[None, :]
    return float(np.min(np.hypot(pts[:, 0], pts[:, 1])))
