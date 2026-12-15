"""Versioned harness-facing bindings of already-verified Rigo tools."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType

from jsonschema import Draft202012Validator

from ...core.digest import fingerprint
from .definitions import REGISTRY


_BASE_ARM = ("focus_view", "project_target", "ee_move", "gripper_set")
_COMMON = {"profile": "motion", "sets": [], "include": list(_BASE_ARM)}
_PRESETS = {
    "matched-arm": _COMMON,
    "cap.franka": {"profile": "manipulation", "include": ["project_target", "segment", "grasp", "place"]},
    "capx.m2": {"profile": "perception", "include": ["project_target", "segment", "ee_move", "gripper_set"]},
    "aspire.cap": {
        "profile": "manipulation",
        "include": ["project_target", "segment", "grasp", "place", "plan_motion"],
    },
    "rax.libero-pro": {"profile": "perception", "include": ["project_target", "native_step"]},
}
DEFAULT_PROFILES = MappingProxyType(
    {
        "agentic_libero": "manipulation",
        "cap": "cap.franka",
        "capx": "capx.m2",
        "aspire": "aspire.cap",
        "rax": "rax.libero-pro",
    }
)
_V1_CATEGORIES = {"planning": "planner", "learned": "learned_skill", "mobile": None}
_RECEIPT = {
    "type": "object",
    "required": ["status", "observation_id", "execution", "verification", "claims"],
    "properties": {
        "status": {"type": "string"},
        "observation_id": {"type": "string"},
        "execution": {
            "type": "object",
            "required": ["controls", "stop"],
            "properties": {"controls": {"type": "integer", "minimum": 0}, "stop": {"type": "string"}},
        },
        "verification": {
            "type": "object",
            "required": ["verdict", "checks"],
            "properties": {"verdict": {"type": "string"}, "checks": {"type": "array"}},
        },
        "claims": {"type": "array"},
    },
}
_OBSERVED_CLAIMS = {
    "segment": ("mask", ("mask_id", "box")),
    "project_target": ("grounded_target", ("target", "position", "frame")),
}


def canonical_profile(settings):
    """Translate a suggested profile without changing the legacy registry schema."""
    profile = {"profile": settings} if isinstance(settings, str) else dict(settings)
    profile.pop("bindings", None)
    if profile.get("profile") in _PRESETS:
        preset = deepcopy(_PRESETS[profile.pop("profile")])
        profile = {**preset, **profile}
    return profile


def _pixel_schema(parameters):
    schema = deepcopy(parameters)
    schema["properties"].pop("pixel")
    schema["properties"].pop("mask_id")
    schema.pop("oneOf")
    schema["properties"].update(x={"type": "integer"}, y={"type": "integer"})
    schema["required"] = ["camera", "x", "y"]
    return schema


def _receipt_schema(target):
    schema = deepcopy(_RECEIPT)
    contract = _OBSERVED_CLAIMS.get(target)
    if contract is not None:
        kind, fields = contract
        schema["properties"]["claims"]["items"] = {
            "type": "object",
            "required": ["kind", "value", "observation_id"],
            "properties": {
                "kind": {"const": kind},
                "value": {"type": "object", "required": list(fields)},
                "observation_id": {"type": "string"},
            },
        }
    return schema


@dataclass(frozen=True)
class BoundTool:
    exposed: str
    target: str
    wrapper: str
    schema: dict

    def arguments(self, value):
        if not Draft202012Validator(self.schema["parameters"]).is_valid(value):
            raise ValueError(f"Arguments do not match {self.exposed!r}")
        if self.wrapper == "pixel_xy":
            return {"camera": value["camera"], "pixel": [value["x"], value["y"]]}
        return value


def _category(definition):
    if mapped := _V1_CATEGORIES.get(definition.group, definition.group):
        return "control" if definition.name == "gripper_set" else mapped
    return "navigation" if definition.name == "navigate" else "manipulation"


def describe_binding(exposed, target, wrapper, spec):
    parameters = spec.parameters
    if wrapper == "pixel_xy" and target == "project_target":
        parameters = _pixel_schema(parameters)
    elif wrapper != "identity":
        raise ValueError(f"Incompatible wrapper {wrapper!r} for {target!r}")
    definition = REGISTRY[target]
    return BoundTool(
        exposed,
        target,
        wrapper,
        {
            "name": exposed,
            "description": spec.description,
            "parameters": parameters,
            "returns": _receipt_schema(target),
            "version": spec.version,
            "category": _category(definition),
            "effect": spec.effect.value,
            "provider": spec.provider,
            "frames": sorted(spec.parameters.get("properties", {}).get("frame", {}).get("enum", ())),
            "units": definition.units,
            "requires": sorted(spec.requires),
        },
    )


class ToolBindings:
    """Adapt schemas and arguments. The session remains the executor."""

    def __init__(self, specs, overrides=None, *, profile_digest=None):
        if overrides is not None and not isinstance(overrides, Mapping):
            raise ValueError("tools.bindings must be a mapping")
        by_name = {name: describe_binding(name, name, "identity", spec) for name, spec in specs.items()}
        for exposed, entry in (overrides or {}).items():
            if (
                not isinstance(exposed, str)
                or not exposed.isidentifier()
                or exposed in {"observe", "finish", "describe_tool", "revise", "run_skill"}
            ):
                raise ValueError(f"Invalid or reserved binding name {exposed!r}")
            if isinstance(entry, str):
                entry = {"tool": entry}
            if not isinstance(entry, Mapping) or entry.keys() - {"tool", "wrapper"}:
                raise ValueError(f"Invalid tool binding for {exposed!r}")
            target = entry.get("tool")
            if not isinstance(target, str) or target not in specs:
                raise ValueError(f"Required tool {target!r} is unavailable for {exposed!r}")
            by_name[exposed] = describe_binding(exposed, target, entry.get("wrapper", "identity"), specs[target])
        self._bindings = by_name
        self.specs = [deepcopy(binding.schema) for binding in by_name.values()]
        self.evidence = {
            "profile": profile_digest,
            "bindings": [
                {"tool": binding.target, "wrapper": binding.wrapper, "wrapper_version": 1, **deepcopy(binding.schema)}
                for binding in by_name.values()
            ],
        }
        self.digest = fingerprint(self.evidence)

    def resolve(self, name, args):
        if name not in self._bindings:
            raise ValueError(f"Tool {name!r} is unavailable in the active profile")
        binding = self._bindings[name]
        return binding.target, binding.arguments(args)

    def validate_receipt(self, name, receipt):
        if not Draft202012Validator(self._bindings[name].schema["returns"]).is_valid(receipt):
            raise ValueError(f"Dispatcher receipt does not match the contract for {name!r}")
