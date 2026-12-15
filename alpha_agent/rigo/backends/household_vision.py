"""Measured RGB-D evidence for the mobile household tools."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def yaw_matrix(yaw):
    return np.array([[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]])


def _calibration(view):
    depth = np.asarray(view.get("depth", ()))
    intrinsic = np.asarray(view.get("intrinsics", ()))
    transform = np.asarray(view.get("camera_to_world", ()))
    if (
        depth.ndim != 2
        or intrinsic.shape != (3, 3)
        or transform.shape != (4, 4)
        or not np.isfinite(intrinsic).all()
        or not np.isfinite(transform).all()
        or abs(np.linalg.det(intrinsic)) < 1e-9
        or abs(np.linalg.det(transform)) < 1e-9
    ):
        return None
    return depth, intrinsic, transform


def _cloud(view, stride):
    if (calibration := _calibration(view)) is None:
        return np.empty((0, 3))
    depth, intr, transform = calibration
    rows, cols = np.mgrid[: depth.shape[0] : stride, : depth.shape[1] : stride]
    distances = depth[rows, cols]
    valid = np.isfinite(distances) & (distances > 0.03) & (distances < 8.0)
    pixels = np.column_stack((cols[valid], rows[valid], np.ones(valid.sum())))
    points = np.einsum("ni,ji->nj", pixels, np.linalg.inv(intr)) * distances[valid, None]
    return np.einsum("ni,ji->nj", points, transform[:3, :3]) + transform[:3, 3]


def corridor_status(cameras, base, yaw, travel):
    """Demand visible floor across a short swept corridor and reject measured obstacles."""
    length = float(np.linalg.norm(travel))
    if length <= 1e-6:
        return None
    rotation = yaw_matrix(yaw)
    clouds = [_cloud(view, 4) for view in cameras.values() if view.get("frame", "world") == "world"]
    if not clouds:
        return "route_unobserved"
    points = np.einsum("ni,ij->nj", np.concatenate(clouds) - base, rotation)
    direction = travel / length
    lateral = np.array([-direction[1], direction[0]])
    along = np.einsum("ni,i->n", points[:, :2], direction)
    across, height = np.einsum("ni,i->n", points[:, :2], lateral), points[:, 2]
    # The swept footprint includes the pinned Omron chassis diagonal and a small margin.
    radius = 0.44
    ahead = (along >= radius) & (along <= length + radius) & (np.abs(across) <= radius)
    if np.count_nonzero(ahead & (height >= 0.11) & (height <= 0.95)) >= 3:
        return "route_blocked"
    floor = ahead & (np.abs(height) < 0.10)
    for distance in np.linspace(radius, length + radius - 0.025, max(2, int(np.ceil(length / 0.08)))):
        band = floor & (np.abs(along - distance) < 0.08)
        if not all(
            np.count_nonzero(band & (np.abs(across - lateral_offset) < 0.13)) >= 2
            for lateral_offset in (-0.29, 0.0, 0.29)
        ):
            return "route_unobserved"
    return None


def visible_opening(cameras, target):
    """Return conservative inside bounds only with visible depth at a rim and lower interior."""
    region = target.get("region")
    view = cameras.get(target.get("camera"))
    if not isinstance(region, dict) or view is None or region.get("frame") != "world":
        return None
    low, high = np.asarray(region.get("lower_m", ())), np.asarray(region.get("upper_m", ()))
    if low.shape != (3,) or high.shape != (3,) or not (np.isfinite(low).all() and np.isfinite(high).all()):
        return None
    size = high - low
    if not (np.all(size >= [0.12, 0.12, 0.06]) and np.all(size <= [0.80, 0.80, 0.55])):
        return None
    points = _cloud(view, 2)
    in_bounds = np.all((points[:, :2] >= low[:2] - 0.03) & (points[:, :2] <= high[:2] + 0.03), axis=1)
    rim = in_bounds & (np.abs(points[:, 2] - high[2]) < 0.025)
    sides = [
        np.count_nonzero(rim & (np.abs(points[:, axis] - edge) < 0.035)) >= 4
        for axis in (0, 1)
        for edge in (low[axis], high[axis])
    ]
    inner = np.all((points[:, :2] >= low[:2] + 0.035) & (points[:, :2] <= high[:2] - 0.035), axis=1)
    bottom = inner & (points[:, 2] >= low[2] - 0.025) & (points[:, 2] < high[2] - 0.045)
    if sum(sides) < 3 or np.count_nonzero(bottom) < 4:
        return None
    return low, high


@dataclass(frozen=True)
class TrackedPatch:
    camera: str
    centered: np.ndarray

    @classmethod
    def capture(cls, cameras, target):
        camera = target.get("camera")
        pixel = target.get("pixel")
        if camera not in cameras or not isinstance(pixel, list | tuple) or len(pixel) != 2:
            return None
        x, y = map(int, pixel)
        rgb = np.asarray(cameras[camera]["rgb"])
        if not (3 <= x < rgb.shape[1] - 3 and 3 <= y < rgb.shape[0] - 3):
            return None
        patch = rgb[y - 3 : y + 4, x - 3 : x + 4].astype(float)
        centered = patch - patch.mean(axis=(0, 1), keepdims=True)
        if np.linalg.norm(centered) < 35.0:
            return None
        return cls(camera, centered)

    def measure(self, cameras, predicted, *, search=13):
        """Search near the projected prediction, then independently measure depth at the match."""
        view = cameras.get(self.camera)
        if view is None or (calibration := _calibration(view)) is None:
            return None
        depth, intr, transform = calibration
        local = np.linalg.solve(transform, np.r_[predicted, 1.0])[:3]
        if not np.isfinite(local).all() or local[2] <= 0.03:
            return None
        px, py = np.rint((intr @ local)[:2] / local[2]).astype(int)
        lo_x, hi_x = max(3, px - search), min(depth.shape[1] - 4, px + search)
        lo_y, hi_y = max(3, py - search), min(depth.shape[0] - 4, py + search)
        if lo_x > hi_x or lo_y > hi_y:
            return None
        crop = np.asarray(view["rgb"])[lo_y - 3 : hi_y + 4, lo_x - 3 : hi_x + 4].astype(float)
        patches = sliding_window_view(crop, (7, 7), axis=(0, 1)).transpose(0, 1, 3, 4, 2)
        patches = patches - patches.mean(axis=(2, 3), keepdims=True)
        scores = (patches * self.centered).sum(axis=(2, 3, 4)) / np.maximum(
            1.0, np.linalg.norm(self.centered) * np.sqrt((patches**2).sum(axis=(2, 3, 4)))
        )
        row, col = np.unravel_index(np.argmax(scores), scores.shape)
        peak = float(scores[row, col])
        nearby_rows, nearby_cols = np.ogrid[: scores.shape[0], : scores.shape[1]]
        alternatives = scores[(nearby_rows - row) ** 2 + (nearby_cols - col) ** 2 >= 16]
        if peak < 0.70 or (len(alternatives) and peak - float(alternatives.max()) < 0.04):
            return None
        x, y = lo_x + col, lo_y + row
        distance = depth[y, x]
        if not np.isfinite(distance) or distance <= 0.03:
            return None
        ray = np.linalg.solve(intr, np.array([x, y, 1.0])) * distance
        return (transform @ np.r_[ray, 1.0])[:3]


@dataclass(frozen=True)
class TrackedObject:
    """Cross-view patches agree on the same observed 3D surface point."""

    patches: tuple[TrackedPatch, ...]

    @classmethod
    def capture(cls, cameras, target, point):
        primary = TrackedPatch.capture(cameras, target)
        patches = [] if primary is None else [primary]
        for name, view in cameras.items():
            if name == target.get("camera") or view.get("frame", "world") != "world":
                continue
            if (calibration := _calibration(view)) is None:
                continue
            depth, intr, transform = calibration
            local = np.linalg.solve(transform, np.r_[point, 1.0])[:3]
            if not np.isfinite(local).all() or local[2] <= 0.03:
                continue
            x, y = np.rint((intr @ local)[:2] / local[2]).astype(int)
            if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
                continue
            if not np.isfinite(depth[y, x]) or abs(depth[y, x] - local[2]) > 0.025:
                continue
            if patch := TrackedPatch.capture(cameras, {"camera": name, "pixel": [x, y]}):
                patches.append(patch)
        return cls(tuple(patches)) if patches else None

    def measure(self, cameras, predicted, *, search=13):
        candidates = []
        for patch in self.patches:
            measured = patch.measure(cameras, predicted, search=search)
            if measured is not None:
                error = np.linalg.norm(measured - predicted)
                if error <= 0.085:
                    candidates.append((error, measured))
        if not candidates:
            return None
        nearest = min(candidates, key=lambda item: item[0])[1]
        if any(np.linalg.norm(measured - nearest) > 0.070 for _, measured in candidates):
            return None
        return nearest
