"""Calibration, task identifiers, and shared AlphaGym conventions."""

import numpy as np

ARMS = ("left", "right")
OVERHEAD = "base_0_rgb"
ALPHAGYM_REVISION = "a79c191b9b063f86c5b446019120f548570d1b6f"
RELAY_TASK = "object_centric.franka_dual_pnp_v1"
COMPOSITION_TASK = "franka_dual_pnp_compose"
T08_TASK = "long_horizon.flexiv_rearrange_v1"
TASKS = {
    "relay": RELAY_TASK,
    "composition": COMPOSITION_TASK,
    "t08": T08_TASK,
    "object_centric.causal_dual_franka_v1": RELAY_TASK,
    "causal_pybullet_dual_franka_composition_v1": COMPOSITION_TASK,
    "long_horizon.causal_dual_flexiv_t08_v1": T08_TASK,
}
SAFE_POSITION = {"left": [-0.46, -0.04, 0.39], "right": [0.46, -0.04, 0.39]}


class ToolFailure(Exception):
    """A bounded control attempt with a policy-visible outcome."""


def vector(values, size):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ToolFailure(f"expected_{size}_finite_coordinates")
    return array


def project_pixel(camera, position):
    optical = np.linalg.solve(camera["camera_to_world"], [*position, 1.0])[:3]
    if optical[2] <= 0:
        raise ToolFailure("point_behind_camera")
    uv = camera["intrinsics"] @ optical
    return (uv[:2] / uv[2]).tolist()


def unproject_pixels(camera, rows, cols):
    rays = np.linalg.solve(camera["intrinsics"], np.stack((cols, rows, np.ones_like(cols))))
    optical = rays * camera["depth"][rows, cols]
    transform = camera["camera_to_world"]
    return (transform[:3, :3] @ optical).T + transform[:3, 3]


def region(camera, pixel, radius):
    u, v = pixel
    height, width = camera["depth"].shape
    rows, cols = np.mgrid[
        max(0, v - radius) : min(height, v + radius + 1), max(0, u - radius) : min(width, u + radius + 1)
    ]
    return rows.ravel(), cols.ravel()
