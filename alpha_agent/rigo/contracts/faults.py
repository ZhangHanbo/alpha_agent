"""Fault schedule normalization shared by evaluation and dataset preparation."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from typing import Any, cast

from ..core.digest import fingerprint
from ..core.validate import finite_builtin


FAULT_FAMILIES = {
    "depth_holes": "perception",
    "tool_timeout": "tool",
    "actuator_scale": "execution",
    "grasp_miss": "execution",
    "tracking_stall": "execution",
    "gripper_width_noise": "feedback",
}


SENSOR_FAULTS = frozenset({"depth_holes", "gripper_width_noise"})


def as_mapping(value: Any) -> dict[str, Any]:
    serialize = getattr(value, "to_dict", None)
    if callable(serialize):
        return cast(dict[str, Any], serialize())
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("Expected a mapping or dataclass")


def _validate_trigger(kind, trigger):
    if trigger.keys() == {"observation"} and kind in SENSOR_FAULTS:
        ordinal = trigger["observation"]
    elif trigger.keys() == {"tool", "nth"} and isinstance(trigger["tool"], str) and trigger["tool"]:
        ordinal = trigger["nth"]
    else:
        raise ValueError(f"Invalid trigger for {kind}")
    if type(ordinal) is not int or ordinal < 1:
        raise ValueError("Fault trigger ordinals start at one")
    if kind in {"actuator_scale", "tracking_stall"} and trigger["tool"] != "ee_move":
        raise ValueError(f"{kind} requires an ee_move trigger")
    if kind == "grasp_miss" and trigger != {"tool": "grasp", "nth": 1}:
        raise ValueError("The native grasp_miss fires on the first qualifying donor grasp")


def normalize_fault(value):
    fault = as_mapping(value)
    if not {"kind", "trigger"} <= fault.keys() or fault.keys() - {"kind", "trigger", "params"}:
        raise ValueError("A fault requires kind, trigger, and optional params")
    kind = getattr(fault["kind"], "value", fault["kind"])
    if not isinstance(kind, str) or kind not in FAULT_FAMILIES:
        raise ValueError(f"Unsupported simulator fault {kind!r}")
    trigger, params = as_mapping(fault["trigger"]), as_mapping(fault.get("params", {}))
    _validate_trigger(kind, trigger)
    params = _fault_params(kind, params)
    return {"kind": kind, "trigger": deepcopy(trigger), "params": deepcopy(params)}


def _fault_params(kind, params):
    if kind == "depth_holes":
        center = params.get("center_px")
        if (
            params.keys() - {"camera", "center_px", "radius_px"}
            or ("camera" in params and not isinstance(params["camera"], str))
            or (
                center is not None
                and (
                    not isinstance(center, tuple | list)
                    or len(center) != 2
                    or any(type(coordinate) is not int or coordinate < 0 for coordinate in center)
                )
            )
        ):
            raise ValueError("Invalid depth hole parameters")
        radius = params.get("radius_px", 16)
        if type(radius) is not int or not 1 <= radius <= 1024:
            raise ValueError("Depth hole radius must be between 1 and 1024 pixels")
        params = {**params, "radius_px": radius}
    elif kind == "gripper_width_noise":
        arm, offset = params.get("arm", "left"), params.get("offset_m", 0.015)
        if (
            params.keys() - {"arm", "offset_m"}
            or arm not in {"left", "right"}
            or (not finite_builtin(offset) or not 0 < abs(offset) <= 0.08)
        ):
            raise ValueError("Invalid gripper width noise parameters")
        params = {"arm": arm, "offset_m": float(offset)}
    elif kind == "actuator_scale":
        factor = params.get("factor", 0.5)
        if params.keys() - {"factor"} or not finite_builtin(factor) or not 0 < factor < 1:
            raise ValueError("Actuator scale must be strictly between zero and one")
        params = {"factor": float(factor)}
    elif params:
        raise ValueError(f"{kind} does not accept parameters")
    return params


def fault_schedule_digest(case):
    """Bind the normalized schedule, including the retained legacy miss condition."""
    case = as_mapping(case)
    normalized = {
        "version": "rigo.faults/v1",
        "condition": case.get("condition", "nominal"),
        "faults": [normalize_fault(fault) for fault in case.get("faults", ())],
    }
    return fingerprint(normalized)
