"""Only server-authorized Python entry points may run in this process."""

from importlib.metadata import entry_points
import os

from .._registration import _bind, valid_label
from ..contracts import ContractError, ToolSpec


def trusted(group, variable, reserved):
    names = {name.strip() for name in os.getenv(variable, "").split(",") if name.strip()}
    if not names:
        return {}
    found = {}
    for ep in entry_points(group=group):
        if ep.name not in names:
            continue
        if ep.name in reserved or ep.name in found:
            raise ContractError(f"Duplicate {group} registration: {ep.name}")
        found[ep.name] = ep.load()
    if missing := names - found.keys():
        raise ContractError(f"Missing {group} registrations: {sorted(missing)}")
    return found


def tool_spec(name, plugin):
    _bind(getattr(plugin, "execute", None), "execute", None, {})
    _bind(getattr(plugin, "describe", None), "describe")
    spec = ToolSpec.from_dict(plugin.describe())
    if (
        not valid_label(name)
        or not name.isidentifier()
        or name in {"finish", "observe", "describe_tool", "revise", "run_skill"}
        or spec.get("name") != name
        or not spec.get("version")
        or not spec.get("description")
        or spec.get("parameters", {}).get("type") != "object"
        or spec.get("effect") not in ("read", "action", "learned")
    ):
        raise ContractError(f"Invalid tool description: {name}")
    required = spec.get("requires", [])
    if (
        not isinstance(required, list)
        or not all(valid_label(s) for s in required)
        or (spec.effect == "read" and required)
        or (spec.effect != "read" and (not required or not spec.get("units") or not spec.get("frame")))
    ):
        raise ContractError(f"Invalid capabilities or action units/frame: {name}")
    return spec
