"""Resolve the tool set and enforce it at the episode boundary."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from jsonschema import Draft202012Validator
import numpy as np


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _vector(length, *, integers=False):
    return {
        "type": "array", "items": {"type": "integer" if integers else "number"},
        "minItems": length, "maxItems": length,
    }


_NAME = {"type": "string", "minLength": 1, "maxLength": 128}
_ARM = {"enum": ["arm", "left", "right"]}
_POSITION = _vector(3)
_PIXEL = _vector(2, integers=True)
_NUMBER = {"type": "number"}
_TARGET = {"oneOf": [_NAME, _object({"camera": _NAME, "pixel": _PIXEL}, ("camera", "pixel"))]}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    group: str
    version: int = 1
    provider: str | None = None

    @property
    def schema(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _skill(name, description, direction=False):
    params = {"arm": _ARM, "target": _TARGET}
    if direction:
        params.update(direction=_POSITION, distance_m={"type": "number", "exclusiveMinimum": 0})
    return ToolSpec(name, description, _object(params, params), "manipulation")


_SPECS = (
    ToolSpec("focus_view", "Show the named camera first.", _object({"camera": _NAME}, ("camera",)), "observation"),
    ToolSpec(
        "project_target", "Ground a pixel or segmentation mask in an aligned metric-depth view.",
        {
            **_object({"camera": _NAME, "pixel": _PIXEL, "mask_id": _NAME}, ("camera",)),
            "oneOf": [{"required": ["pixel"]}, {"required": ["mask_id"]}],
        },
        "geometry",
    ),
    ToolSpec(
        "segment", "Segment an object in the current image using text or a normalized center-x, center-y, width, height box.",
        {
            **_object({
                "camera": _NAME, "prompt": _NAME,
                "box": {**_vector(4), "items": {"type": "number", "minimum": 0, "maximum": 1}},
            }, ("camera",)),
            "anyOf": [{"required": ["prompt"]}, {"required": ["box"]}],
        },
        "perception", provider="sam3",
    ),
    ToolSpec(
        "ee_move", "Move one end effector with a position in the declared world or robot base frame in metres and rotation vector in radians.",
        _object({
            "arm": _ARM, "position": _POSITION, "rotation": _POSITION,
            "frame": {"enum": ["world", "base"]}, "mode": {"enum": ["absolute", "delta"]},
        }, ("arm", "position")), "motion",
    ),
    ToolSpec(
        "gripper_set", "Set a gripper opening width in metres.",
        _object({"arm": _ARM, "width_m": {"type": "number", "minimum": 0, "maximum": 0.15}}, ("arm", "width_m")),
        "motion",
    ),
    ToolSpec(
        "base_move", "Move the base relative to its current orientation. Translation is in metres and yaw in radians.",
        _object({key: _NUMBER for key in ("forward_m", "lateral_m", "yaw_rad")}, ("forward_m", "lateral_m", "yaw_rad")),
        "motion",
    ),
    ToolSpec("torso_move", "Move the torso by a relative amount in metres.", _object({"delta_m": _NUMBER}, ("delta_m",)), "motion"),
    ToolSpec(
        "turn_head", "Turn the physical head relative to its current yaw and pitch, in radians.",
        _object({"yaw_rad": _NUMBER, "pitch_rad": _NUMBER}, ("yaw_rad", "pitch_rad")), "motion",
    ),
    _skill("grasp", "Approach, grasp, and lift an observed target."),
    _skill("place", "Place the held object on an observed target surface."),
    _skill("push", "Push a grounded object in the given world-frame direction and distance in metres.", True),
    _skill("open", "Open a grounded handle along the given direction and distance in metres.", True),
    _skill("close", "Close a grounded handle along the given direction and distance in metres.", True),
    ToolSpec(
        "vla_act", "Run the frozen contact policy for a bounded local subgoal.",
        _object({"subgoal": _NAME, "max_controls": {"type": "integer", "minimum": 1}}, ("subgoal", "max_controls")),
        "learned", provider="vla",
    ),
)
REGISTRY = {spec.name: spec for spec in _SPECS}
_VALIDATORS = {name: Draft202012Validator(spec.parameters) for name, spec in REGISTRY.items()}
_HOST_TOOLS = {"focus_view", "project_target", "segment"}
_PROFILES = {
    "motion": ("observation", "motion"),
    "perception": ("observation", "motion", "geometry", "perception"),
    "manipulation": ("observation", "motion", "geometry", "perception", "manipulation"),
    "learned": ("observation", "motion", "geometry", "perception", "manipulation", "learned"),
}


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _names(config, key, allowed):
    values = config.get(key, [])
    if not isinstance(values, (list, tuple)) or any(type(value) is not str for value in values):
        raise ValueError(f"Tool profile {key} must be a list of names")
    if len(set(values)) != len(values) or set(values) - set(allowed):
        raise ValueError(f"Unknown or duplicate names in tool profile {key}: {values}")
    return set(values)


@dataclass(frozen=True)
class ResolvedTools:
    tools: tuple[ToolSpec, ...]
    digest: str

    @property
    def schemas(self):
        return tuple(tool.schema for tool in self.tools)


def resolve(profile, native, providers=None):
    config = {"profile": profile} if isinstance(profile, str) else dict(profile)
    unknown = config.keys() - {"profile", "sets", "include", "exclude", "providers", "disable_providers", "dependencies"}
    if unknown:
        raise ValueError(f"Unknown tool profile keys: {sorted(unknown)}")
    name = config.get("profile", "manipulation")
    if name not in _PROFILES:
        raise ValueError(f"Unknown tool profile {name!r}")
    groups = _names(config, "sets", {spec.group for spec in _SPECS}) if "sets" in config else set(_PROFILES[name])
    include = _names(config, "include", REGISTRY)
    exclude = _names(config, "exclude", REGISTRY)
    if include & exclude:
        raise ValueError("A tool cannot be both included and excluded")
    available_providers = config.get("providers", {}) if providers is None else providers
    provider_names = {"sam3", "vla"}
    if not isinstance(available_providers, dict) or available_providers.keys() - provider_names:
        raise ValueError("Unknown tool provider")
    if any(not isinstance(provider, dict) for provider in available_providers.values()):
        raise ValueError("Tool providers must have object configurations")
    disabled = _names(config, "disable_providers", provider_names)
    dependencies = config.get("dependencies", {})
    if not isinstance(dependencies, dict) or dependencies.keys() - REGISTRY.keys():
        raise ValueError("Dependencies must be keyed by tool ID")

    native = set(native)
    selected = []
    for spec in _SPECS:
        required = _names(dependencies, spec.name, provider_names)
        if spec.provider:
            required.add(spec.provider)
        supported = (spec.name in native or spec.name in _HOST_TOOLS) and required <= available_providers.keys() - disabled
        if spec.name in include and not supported:
            raise ValueError(f"Required tool {spec.name!r} has an unavailable capability or provider")
        if supported and spec.name not in exclude and (spec.group in groups or spec.name in include):
            selected.append(spec)
    if not selected:
        raise ValueError("The resolved tool profile is empty")
    digest = fingerprint({
        "schemas": [{"version": spec.version, **spec.schema} for spec in selected],
        "providers": available_providers, "disabled": sorted(disabled), "dependencies": dependencies,
    })
    return ResolvedTools(tuple(selected), digest)


def _public_observation(raw, revision, focus):
    cameras = {}
    for name, source in raw["cameras"].items():
        if not isinstance(name, str):
            raise ValueError("Camera names must be strings")
        cameras[name] = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in source.items()
            if key in {"rgb", "depth", "intrinsics", "camera_to_world", "frame"}
        }
    if focus is not None and focus in cameras:
        cameras = {focus: cameras[focus], **{name: camera for name, camera in cameras.items() if name != focus}}
    return {
        "id": f"obs-{revision}", "instruction": str(raw["instruction"]),
        "proprio": np.asarray(raw["proprio"]).copy(), "cameras": cameras,
    }


class InvalidCall(ValueError):
    """A validated tool call cannot be applied to the current observation."""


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


class Dispatcher:
    """One policy tool surface, bounded controls, and observation-scoped references."""

    def __init__(self, adapter, profile="manipulation", *, max_controls, max_controls_per_call=400, segmenter=None):
        if min(max_controls, max_controls_per_call) < 1:
            raise ValueError("Control budgets must be positive")
        self.adapter = adapter
        self.resolved = profile if isinstance(profile, ResolvedTools) else resolve(profile, adapter.capabilities)
        self.tools = self.resolved.schemas
        self.allowed = {tool.name for tool in self.resolved.tools}
        self.max_controls = max_controls
        self.max_controls_per_call = max_controls_per_call
        self.segmenter = segmenter
        self.controls = 0
        self.revision = 0
        self.observation = None
        self.focus = None
        self._cache = {}
        self._targets = {}
        self._masks = {}

    def reset(self, case):
        self.controls = 0
        self.revision = 0
        self.focus = None
        self._cache.clear()
        self._targets.clear()
        self._masks.clear()
        self.observation = _public_observation(self.adapter.reset(case), self.revision, self.focus)
        return self.observation

    def _camera(self, name):
        try:
            return self.observation["cameras"][name]
        except KeyError as error:
            raise InvalidCall("unknown_camera") from error

    def _target(self, camera, pixel):
        view = self._camera(camera)
        pixel = list(map(int, pixel))
        return {
            "position": _camera_target(view, pixel), "frame": view.get("frame", "world"),
            "camera": camera, "pixel": pixel,
        }

    def _view_tool(self, name, args):
        camera_name = args["camera"]
        camera = self._camera(camera_name)
        if name == "focus_view":
            self.focus = camera_name
            self.observation = _public_observation(self.observation, self.revision, self.focus)
            return {"camera": camera_name}
        if name == "segment":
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
                detections.append({
                    "mask_id": mask_id, "box": list(item["box"]), "score": float(item["score"]),
                    "area_pixels": int(x.size),
                })
            return {"detections": detections}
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
        target_id = f"{self.observation['id']}-target-{len(self._targets)}"
        self._targets[target_id] = target
        return {"target": target_id, **target}

    def _native_tool(self, name, args):
        remaining = min(self.max_controls - self.controls, self.max_controls_per_call)
        if remaining <= 0:
            raise InvalidCall("control_budget_exhausted")
        native_args = dict(args)
        if "target" in args:
            target = args["target"]
            if isinstance(target, str):
                if target not in self._targets:
                    raise InvalidCall("stale_or_unknown_target")
                native_args["target"] = self._targets[target]
            else:
                native_args["target"] = self._target(target["camera"], target["pixel"])
        if name == "vla_act":
            remaining = min(remaining, args["max_controls"])
            native_args["max_controls"] = remaining
        result = self.adapter.execute(name, native_args, max_controls=remaining)
        if type(result.get("controls")) is not int or not 0 <= result["controls"] <= remaining:
            raise RuntimeError("Adapter returned invalid native control accounting")
        if result.get("status") not in {"ok", "failed"}:
            raise RuntimeError("Adapter returned an invalid tool outcome")
        self.controls += result["controls"]
        self.revision += 1
        self._masks.clear()
        self._targets.clear()
        self.observation = _public_observation(self.adapter.observe(), self.revision, self.focus)
        return {key: result[key] for key in ("status", "controls", "reason", "evidence") if key in result}

    def dispatch(self, call):
        def reject(reason):
            return {"status": "rejected", "controls": 0, "reason": reason, "observation_id": self.observation["id"]}

        if (
            not isinstance(call, dict) or set(call) != {"id", "tool", "args"}
            or not isinstance(call["id"], str) or not 0 < len(call["id"]) <= 128
            or not isinstance(call["tool"], str) or not isinstance(call["args"], dict)
        ):
            return reject("malformed_call")
        try:
            signature = fingerprint(call)
        except (TypeError, ValueError):
            return reject("malformed_call")
        request_id, name, args = call["id"], call["tool"], call["args"]
        if request_id in self._cache:
            old_signature, original = self._cache[request_id]
            return dict(original) if signature == old_signature else reject("request_id_conflict")
        if name not in self.allowed:
            receipt = reject("tool_unavailable")
        elif not _VALIDATORS[name].is_valid(args):
            receipt = reject("invalid_arguments")
        else:
            try:
                if name in _HOST_TOOLS:
                    receipt = {"status": "ok", "controls": 0, "evidence": self._view_tool(name, args)}
                else:
                    receipt = self._native_tool(name, args)
                receipt["observation_id"] = self.observation["id"]
            except InvalidCall as error:
                receipt = reject(str(error))
        self._cache[request_id] = (signature, dict(receipt))
        return receipt
