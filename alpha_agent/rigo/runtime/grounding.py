"""Bind projected targets and masks to the current public observation."""

from math import dist, hypot

import numpy as np

from ..core.errors import InvalidCall
from .tools.definitions import DEFAULT_STANDOFF_M, MOBILE_REFS


def _camera_target(camera, pixel):
    try:
        depth = np.asarray(camera["depth"], dtype=float)
        intrinsic = np.asarray(camera["intrinsics"], dtype=float)
        transform = np.asarray(camera["camera_to_world"], dtype=float)
    except KeyError as error:
        raise InvalidCall("camera_has_no_calibrated_depth") from error
    x, y = map(int, pixel)
    if depth.ndim != 2 or intrinsic.shape != (3, 3) or transform.shape != (4, 4):
        raise InvalidCall("camera_has_no_calibrated_depth")
    if not 0 <= x < depth.shape[1] or not 0 <= y < depth.shape[0]:
        raise InvalidCall("pixel_out_of_bounds")
    if not np.isfinite(depth[y, x]) or depth[y, x] <= 0:
        raise InvalidCall("invalid_depth")
    try:
        ray = np.linalg.solve(intrinsic, [x, y, 1.0])
    except np.linalg.LinAlgError as error:
        raise InvalidCall("camera_has_no_calibrated_depth") from error
    position = transform @ np.r_[ray * depth[y, x], 1.0]
    if not np.isfinite(position).all():
        raise InvalidCall("invalid_projection")
    return position[:3].tolist()


def _mask_region(camera, x, y):
    if x.size < 8:
        return None
    indices = np.linspace(0, x.size - 1, min(512, x.size), dtype=int)
    x, y = x[indices], y[indices]
    pixels = np.vstack((x, y, np.ones(x.size)))
    rays = np.linalg.solve(np.asarray(camera["intrinsics"]), pixels)
    points = np.asarray(camera["camera_to_world"]) @ np.vstack(
        (rays * np.asarray(camera["depth"])[y, x], np.ones(x.size))
    )
    if not np.isfinite(points).all():
        return None
    lower, upper = np.quantile(points[:3], (0.05, 0.95), axis=1)
    return {"frame": camera.get("frame", "world"), "lower_m": lower.tolist(), "upper_m": upper.tolist()}


class Grounding:
    def __init__(self, view, *, segmenter=None, named_target_tools=(), mobile=False):
        self.view = view
        self.segmenter = segmenter
        self.named_target_tools = frozenset(named_target_tools)
        self.mobile = mobile
        self._targets = {}
        self._masks = {}

    @property
    def observation(self):
        return self.view.observation

    def clear(self):
        self._targets.clear()
        self._masks.clear()

    def _camera(self, name):
        try:
            return self.observation["cameras"][name]
        except KeyError as error:
            raise InvalidCall("unknown_camera") from error

    def _target(self, camera, pixel):
        view = self._camera(camera)
        pixel = list(map(int, pixel))
        return {
            "position": _camera_target(view, pixel),
            "frame": view.get("frame", "world"),
            "camera": camera,
            "pixel": pixel,
        }

    def focus_call(self, args):
        camera_name = args["camera"]
        self._camera(camera_name)
        self.view.select(camera_name)
        return {"camera": camera_name}

    def segment_call(self, args):
        camera_name = args["camera"]
        camera = self._camera(camera_name)
        if self.segmenter is None:
            raise RuntimeError("Configured segmenter is unavailable")
        detections = []
        if "box" in args:
            if args["box"][2] <= 0 or args["box"][3] <= 0:
                raise InvalidCall("invalid_visual_prompt")
            items = self.segmenter(camera["rgb"], args.get("prompt"), box=args["box"])
        else:
            items = self.segmenter(camera["rgb"], args["prompt"])
        for item in items:
            mask = np.asarray(item["mask"], dtype=bool)
            if mask.shape != camera["rgb"].shape[:2] or not mask.any():
                continue
            mask_id = f"{self.observation['id']}-mask-{len(self._masks)}"
            self._masks[mask_id] = (camera_name, mask)
            y, x = np.nonzero(mask)
            detections.append(
                {
                    "mask_id": mask_id,
                    "box": list(item["box"]),
                    "score": float(item["score"]),
                    "area_pixels": int(x.size),
                }
            )
        return {"detections": detections}

    def project_call(self, args):
        camera_name = args["camera"]
        camera = self._camera(camera_name)
        if "mask_id" in args:
            mask_ref = self._masks.get(args["mask_id"])
            if mask_ref is None or mask_ref[0] != camera_name:
                raise InvalidCall("stale_or_unknown_mask")
            depth = camera.get("depth")
            if depth is None:
                raise InvalidCall("camera_has_no_calibrated_depth")
            valid = mask_ref[1] & np.isfinite(depth) & (depth > 0)
            y, x = np.nonzero(valid)
            if not x.size:
                raise InvalidCall("invalid_depth")
            index = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
            pixel = [int(x[index]), int(y[index])]
        else:
            pixel = args["pixel"]
        target = self._target(camera_name, pixel)
        if self.mobile and "mask_id" in args and (region := _mask_region(camera, x, y)) is not None:
            target["region"] = region
        target_id = f"{self.observation['id']}-target-{len(self._targets)}"
        self._targets[target_id] = target
        return {"target": target_id, **target}

    def ground_arguments(self, args, name=None):
        """Resolve a target against the current snapshot without calling the backend."""
        if name in MOBILE_REFS:
            return self._mobile_arguments(name, args)
        native_args = dict(args)
        if "target" in args and name not in self.named_target_tools:
            target = args["target"]
            if isinstance(target, str):
                native_args["target"] = self._resolve(target, tracked=self.mobile and name == "grasp")
            else:
                native_args["target"] = self._target(target["camera"], target["pixel"])
        return native_args

    def _resolve(self, ref, *, tracked):
        if ref not in self._targets:
            raise InvalidCall("stale_or_unknown_target")
        value = self._targets[ref]
        return {**value, "ref": ref} if tracked else value

    def _mobile_arguments(self, name, args):
        native = dict(args)
        native["target"] = self._resolve(native.pop(MOBILE_REFS[name]), tracked=True)
        if native["target"]["frame"] not in ("world", "base"):
            raise InvalidCall("unsupported_target_frame")
        if name == "navigate":
            native.setdefault("standoff_m", DEFAULT_STANDOFF_M)
        if name == "actuate":
            self._actuation_arguments(native)
        return native

    def _actuation_arguments(self, args):
        mechanism, operation = args["mechanism"], args["operation"]
        if (mechanism == "button") != (operation == "press"):
            raise InvalidCall("unsupported_actuation")
        if mechanism == "button" and args["distance_m"] > 0.05:
            raise InvalidCall("actuation_out_of_bounds")
        magnitude = hypot(*args["direction"])
        if not np.isfinite(magnitude) or not 1e-6 <= magnitude <= 2.0:
            raise InvalidCall("invalid_actuation_direction")
        args["direction"] = [coordinate / magnitude for coordinate in args["direction"]]
        pivot = args.pop("pivot_ref", None)
        if (mechanism == "hinge") != (pivot is not None):
            raise InvalidCall("hinge_requires_grounded_pivot")
        if pivot is not None:
            target = args["target"]
            position = self._resolve(pivot, tracked=True)
            radius = dist(position["position"], target["position"])
            if position["frame"] != target["frame"] or not 0.02 <= radius <= 1.0:
                raise InvalidCall("invalid_hinge_geometry")
            args["pivot"] = position
