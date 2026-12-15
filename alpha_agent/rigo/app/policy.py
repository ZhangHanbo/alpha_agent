"""Managed autonomy policy shared by all configured Rigo sessions."""

import os

from ..contracts import AutonomyMode
from ..core.jsonio import read_json


def managed_ceiling(backend):
    managed_path = os.environ.get("RIGO_MANAGED_POLICY")
    policy = read_json(managed_path) if managed_path else {}
    return AutonomyMode(policy.get("ceilings", {}).get(backend, "bounded_auto"))


def session_policy(config):
    runtime = dict(config.get("runtime", {}))
    ceiling = managed_ceiling(config["backend"])
    requested = AutonomyMode(runtime.pop("ceiling", ceiling))
    ranks = list(AutonomyMode)
    if ranks.index(requested) > ranks.index(ceiling):
        raise ValueError("Task ceiling exceeds the managed Rigo simulation ceiling")
    runtime.setdefault("mode", min(AutonomyMode.BOUNDED_AUTO, requested, key=ranks.index))
    return runtime, requested
