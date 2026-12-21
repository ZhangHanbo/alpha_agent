"""Tool definitions and profile resolution shared by all entry points."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from ...contracts import EffectClass, Predicate
from ...core.digest import fingerprint


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _vector(length, *, integers=False):
    return {
        "type": "array",
        "items": {"type": "integer" if integers else "number"},
        "minItems": length,
        "maxItems": length,
    }


_NAME = {"type": "string", "minLength": 1, "maxLength": 128}
_ARM = {"enum": ["arm", "left", "right"]}
_POSITION = _vector(3)
_PIXEL = _vector(2, integers=True)
_NUMBER = {"type": "number"}
_TARGET = {"oneOf": [_NAME, _object({"camera": _NAME, "pixel": _PIXEL}, ("camera", "pixel"))]}
MOBILE_REFS = {"navigate": "landmark_ref", "place_at": "destination_ref", "actuate": "fixture_ref"}
DEFAULT_STANDOFF_M = 0.55


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict
    group: str
    version: int = 1
    provider: str | None = None
    effect: EffectClass = EffectClass.NONE
    effect_rule: Callable | None = None
    postconditions: tuple[str, ...] = ()
    expectation: Callable | None = None
    host: Callable | None = None
    planner: bool = False
    gathers_evidence: bool = False
    recovers_to_safe_pose: bool = False
    claims: Callable | None = None
    default_frame: str | None = None
    control_limit_arg: str | None = None
    lease: Callable | None = None
    units: tuple[str, ...] = ()
    environment: str | None = None

    @property
    def schema(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _skill(name, description, direction=False, *, postconditions=()):
    params = {"arm": _ARM, "target": _TARGET}
    if direction:
        params.update(direction=_POSITION, distance_m={"type": "number", "exclusiveMinimum": 0})
    return ToolDefinition(
        name,
        description,
        _object(params, params),
        "manipulation",
        effect=EffectClass.CONTACT,
        postconditions=postconditions,
    )


def _policy_expectation(spec, call, observation):
    """A bounded prefix confirms execution only. Physical goals require independent evidence."""
    if spec is None or "policy_prefix" not in spec.postconditions:
        return ()
    return (
        Predicate(
            "policy_prefix",
            {
                "request_id": call.request_id,
                "observation_id": observation["id"],
                "max_controls": call.args.get("max_controls"),
            },
        ),
    )


def _motion_expectation(spec, call, observation):
    """Ground the motion target against the observation used by the call."""
    if spec is None or "ee_at" not in spec.postconditions:
        return ()
    args = call.args
    position = args.get("position")
    frame = args.get("frame", "world")
    if not isinstance(position, list) or len(position) != 3 or not all(type(x) in (int, float) for x in position):
        return ()
    if args.get("mode") == "delta":
        arm = observation["robot"].get(args.get("arm"), {})
        current = arm.get("ee_pose_wxyz", ())
        if len(current) < 3 or arm.get("frame", "world") != frame:
            return ()
        position = [origin + delta for origin, delta in zip(current[:3], position, strict=True)]
    return (Predicate("ee_at", {"arm": args.get("arm"), "pose": {"position": position, "frame": frame}, "tol": 0.02}),)


def _gripper_effect(args, observation):
    """Raise release risk using measured arm state."""
    robot = observation.get("robot", {}).get(args.get("arm"), {})
    measured_width = robot.get("gripper_width_m")
    pose = robot.get("ee_pose_wxyz", ())
    opening = isinstance(measured_width, int | float) and isinstance(args.get("width_m"), int | float)
    if opening and args["width_m"] > measured_width and robot.get("held_ref") and len(pose) >= 3 and pose[2] > 0.15:
        return EffectClass.IRREVERSIBLE
    return EffectClass.CONTACT


def _claims(values, source, kind, reason, observation):
    return [
        {
            "value": value,
            "kind": kind,
            "confidence": None,
            "reported_confidence": value.get("score"),
            "plausibility": reason,
            "source": source,
            "observation_id": observation["id"],
        }
        for value in values
    ]


def _segment_claims(native, observation):
    values = native.get("evidence", {}).get("detections", [])
    return _claims(values, "segment", "mask", "valid_mask", observation)


def _target_claims(native, observation):
    evidence = native.get("evidence", {})
    return _claims(
        [evidence] if "target" in evidence else [], "project_target", "grounded_target", "metric_depth", observation
    )


def _workspace_lease(safety):
    if safety.workspace is None:
        return {}
    frame, lower, upper = safety.workspace
    return {"workspace": {"frame": frame, "lower_m": list(lower), "upper_m": list(upper)}}


def _mobile_lease(safety):
    return {"require_native_bounded": True, **_workspace_lease(safety)}


_SPECS = (
    ToolDefinition(
        "focus_view",
        "Show the named camera first.",
        _object({"camera": _NAME}, ("camera",)),
        "observation",
        host=lambda view, args: view.focus_call(args),
        gathers_evidence=True,
    ),
    ToolDefinition(
        "project_target",
        "Ground a pixel or segmentation mask in an aligned metric-depth view.",
        {
            **_object({"camera": _NAME, "pixel": _PIXEL, "mask_id": _NAME}, ("camera",)),
            "oneOf": [{"required": ["pixel"]}, {"required": ["mask_id"]}],
        },
        "geometry",
        host=lambda view, args: view.project_call(args),
        gathers_evidence=True,
        claims=_target_claims,
    ),
    ToolDefinition(
        "segment",
        "Segment an object in the current image using text or a normalized center-x, center-y, width, height box.",
        {
            **_object(
                {
                    "camera": _NAME,
                    "prompt": _NAME,
                    "box": {**_vector(4), "items": {"type": "number", "minimum": 0, "maximum": 1}},
                },
                ("camera",),
            ),
            "anyOf": [{"required": ["prompt"]}, {"required": ["box"]}],
        },
        "perception",
        provider="sam3",
        host=lambda view, args: view.segment_call(args),
        gathers_evidence=True,
        claims=_segment_claims,
    ),
    ToolDefinition(
        "ee_move",
        "Move one end effector with a position in the declared world or robot base frame in metres and rotation vector in radians.",
        _object(
            {
                "arm": _ARM,
                "position": _POSITION,
                "rotation": _POSITION,
                "frame": {"enum": ["world", "base"]},
                "mode": {"enum": ["absolute", "delta"]},
            },
            ("arm", "position"),
        ),
        "motion",
        effect=EffectClass.FREE_MOTION,
        postconditions=("ee_at",),
        expectation=_motion_expectation,
        default_frame="world",
        recovers_to_safe_pose=True,
        units=("m", "rad"),
    ),
    ToolDefinition(
        "gripper_set",
        "Set a gripper opening width in metres.",
        _object({"arm": _ARM, "width_m": {"type": "number", "minimum": 0, "maximum": 0.15}}, ("arm", "width_m")),
        "motion",
        effect=EffectClass.CONTACT,
        effect_rule=_gripper_effect,
        units=("m",),
        postconditions=("gripper_at",),
    ),
    ToolDefinition(
        "base_move",
        "Move the base relative to its current orientation. Translation is in metres and yaw in radians.",
        _object({key: _NUMBER for key in ("forward_m", "lateral_m", "yaw_rad")}, ("forward_m", "lateral_m", "yaw_rad")),
        "motion",
        effect=EffectClass.FREE_MOTION,
    ),
    ToolDefinition(
        "torso_move",
        "Move the torso by a relative amount in metres.",
        _object({"delta_m": _NUMBER}, ("delta_m",)),
        "motion",
        effect=EffectClass.FREE_MOTION,
    ),
    ToolDefinition(
        "turn_head",
        "Turn the physical head relative to its current yaw and pitch, in radians.",
        _object({"yaw_rad": _NUMBER, "pitch_rad": _NUMBER}, ("yaw_rad", "pitch_rad")),
        "motion",
        effect=EffectClass.SENSE_MOTION,
    ),
    _skill("grasp", "Approach, grasp, and lift an observed target.", postconditions=("held",)),
    _skill("place", "Place the held object on an observed target surface.", postconditions=("released",)),
    _skill("push", "Push a grounded object in the given world-frame direction and distance in metres.", True),
    _skill("open", "Open a grounded handle along the given direction and distance in metres.", True),
    _skill("close", "Close a grounded handle along the given direction and distance in metres.", True),
    ToolDefinition(
        "navigate",
        "Navigate to a working position near a fresh landmark reference from project_target. Standoff is in metres.",
        _object(
            {
                "landmark_ref": _NAME,
                "standoff_m": {"type": "number", "minimum": 0.3, "maximum": 1.2},
            },
            ("landmark_ref",),
        ),
        "mobile",
        effect=EffectClass.FREE_MOTION,
        postconditions=("base_near",),
        lease=_mobile_lease,
    ),
    ToolDefinition(
        "place_at",
        "Place the carried object on, in, or next to a destination grounded by project_target.",
        _object(
            {"arm": _ARM, "destination_ref": _NAME, "relation": {"enum": ["on", "in", "next_to"]}},
            ("arm", "destination_ref", "relation"),
        ),
        "mobile",
        effect=EffectClass.CONTACT,
        postconditions=("released", "placement"),
        lease=_mobile_lease,
    ),
    ToolDefinition(
        "actuate",
        "Open or close a grounded slider or hinge, or press a button. Direction is in the target frame.",
        _object(
            {
                "arm": _ARM,
                "fixture_ref": _NAME,
                "operation": {"enum": ["open", "close", "press"]},
                "mechanism": {"enum": ["slider", "hinge", "button"]},
                "direction": _POSITION,
                "distance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.35},
                "pivot_ref": _NAME,
            },
            ("arm", "fixture_ref", "operation", "mechanism", "direction", "distance_m"),
        ),
        "mobile",
        effect=EffectClass.CONTACT,
        postconditions=("fixture_at",),
        lease=_mobile_lease,
    ),
    ToolDefinition(
        "native_step",
        "Apply one bounded native action in the environment's declared ActionSpec.",
        _object({"action": {"type": "array", "items": _NUMBER, "minItems": 1}}, ("action",)),
        "control",
        effect=EffectClass.FREE_MOTION,
        lease=_mobile_lease,
    ),
    ToolDefinition(
        "plan_task",
        "Return symbolic task plan candidates without executing them.",
        _object({}),
        "planning",
        planner=True,
    ),
    ToolDefinition(
        "plan_motion",
        "Plan a collision-checked approach without executing it.",
        _object({"arm": _ARM, "position": _POSITION, "rotation": _POSITION}, ("arm", "position")),
        "planning",
        planner=True,
    ),
    ToolDefinition(
        "vla_act",
        "Run the frozen contact policy for a bounded local subgoal.",
        _object({"subgoal": _NAME, "max_controls": {"type": "integer", "minimum": 1}}, ("subgoal", "max_controls")),
        "learned",
        provider="vla",
        expectation=_policy_expectation,
        effect=EffectClass.CONTACT,
        control_limit_arg="max_controls",
        lease=_workspace_lease,
    ),
)


def _autolife_tools():
    try:
        from cap_harness.autolife import tool_specs
    except ModuleNotFoundError as error:
        if error.name not in {"cap_harness", "cap_harness.autolife"}:
            raise
        return
    for spec in tool_specs():
        read = spec["effect"] == "read"
        if spec["effect"] not in {"action", "read"}:
            raise ValueError("Unknown AutoLife tool effect")
        yield ToolDefinition(
            spec["name"],
            spec["description"],
            spec["parameters"],
            "autolife",
            effect=EffectClass.NONE if read else EffectClass.FREE_MOTION,
            environment="autolife",
            planner=read,
            lease=_mobile_lease,
        )


AUTOLIFE_TOOLS = tuple(_autolife_tools())
REGISTRY = {spec.name: spec for spec in (*_SPECS, *AUTOLIFE_TOOLS)}
if len(REGISTRY) != len(_SPECS) + len(AUTOLIFE_TOOLS):
    raise ValueError("Duplicate native tool name")


def definition_for(name: str) -> ToolDefinition | None:
    return REGISTRY.get(name)


_PROFILES = {
    "motion": ("observation", "motion"),
    "perception": ("observation", "motion", "geometry", "perception"),
    "manipulation": ("observation", "motion", "geometry", "perception", "manipulation"),
    "learned": ("observation", "motion", "geometry", "perception", "manipulation", "learned"),
    "t08-planner": ("observation", "motion", "geometry", "perception", "manipulation", "planning"),
    "mobile-household": ("observation", "geometry", "perception", "mobile"),
}
_MOBILE_TOOLS = frozenset({"focus_view", "segment", "project_target", "grasp", *MOBILE_REFS})


def _names(config, key, allowed):
    values = config.get(key, [])
    if not isinstance(values, list | tuple) or any(type(value) is not str for value in values):
        raise ValueError(f"Tool profile {key} must be a list of names")
    if len(set(values)) != len(values) or set(values) - set(allowed):
        raise ValueError(f"Unknown or duplicate names in tool profile {key}: {values}")
    return set(values)


@dataclass(frozen=True)
class ResolvedTools:
    tools: tuple[ToolDefinition, ...]
    digest: str

    @property
    def schemas(self):
        return tuple(tool.schema for tool in self.tools)


def resolve(profile, native, providers=None):
    config = {"profile": profile} if isinstance(profile, str) else dict(profile)
    unknown = config.keys() - {
        "profile",
        "sets",
        "include",
        "exclude",
        "providers",
        "disable_providers",
        "dependencies",
    }
    if unknown:
        raise ValueError(f"Unknown tool profile keys: {sorted(unknown)}")
    name = config.get("profile", "manipulation")
    if name not in _PROFILES:
        raise ValueError(f"Unknown tool profile {name!r}")
    groups = (
        _names(config, "sets", {spec.group for spec in REGISTRY.values()}) if "sets" in config else set(_PROFILES[name])
    )
    include = _names(config, "include", REGISTRY)
    exclude = _names(config, "exclude", REGISTRY)
    if include & exclude:
        raise ValueError("A tool cannot be both included and excluded")
    if name == "mobile-household":
        include |= _MOBILE_TOOLS - exclude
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
    for spec in REGISTRY.values():
        required = _names(dependencies, spec.name, provider_names)
        if spec.provider:
            required.add(spec.provider)
        supported = (spec.name in native or spec.host is not None) and required <= available_providers.keys() - disabled
        if spec.name in include and not supported:
            raise ValueError(f"Required tool {spec.name!r} has an unavailable capability or provider")
        if supported and spec.name not in exclude and (spec.group in groups or spec.name in include):
            if name == "mobile-household" and spec.name == "grasp":
                spec = replace(
                    spec,
                    description="Approach, grasp, and lift a fresh object reference from project_target.",
                    parameters=_object({"arm": _ARM, "target": _NAME}, ("arm", "target")),
                    lease=_mobile_lease,
                )
            selected.append(spec)
    if not selected and not (config.get("sets") == [] and config.get("include") == []):
        raise ValueError("The resolved tool profile is empty")
    digest = fingerprint(
        {
            "schemas": [{"version": spec.version, **spec.schema} for spec in selected],
            "providers": available_providers,
            "disabled": sorted(disabled),
            "dependencies": dependencies,
        }
    )
    return ResolvedTools(tuple(selected), digest)
