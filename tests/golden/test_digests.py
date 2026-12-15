"""Freeze packaged tool profiles using the actual backend capability cards."""

from alpha_agent.rigo.backends.alphagym_legacy import AlphaGym
from alpha_agent.rigo.backends.alphagym.open_tabletop import OpenTabletopBackend
from alpha_agent.rigo.backends.behavior import native_capabilities
from alpha_agent.rigo.backends.libero import LiberoBackend
from alpha_agent.rigo.backends.robocasa import MOTION
from alpha_agent.rigo.backends.t08 import T08
from alpha_agent.rigo.contracts.open_task import is_open_tabletop
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.tools.profiles import resolve

from tests.fakes import FakeBackend, make_case
from .test_configs import packaged_configs, read_packaged


def _capabilities(config, suite):
    simulator = config.get("simulator", {})
    overrides = {}
    if suite == "behavior":
        capabilities = native_capabilities(simulator)
    elif suite == "robocasa":
        capabilities = MOTION | set(simulator.get("contact_tools", ()))
        if simulator.get("vla_factory") or simulator.get("vla", {}).get("kind") == "rldx":
            capabilities = capabilities | {"vla_act"}
    elif suite == "libero":
        capabilities = LiberoBackend.capabilities
        if simulator.get("hive_pi"):
            capabilities = capabilities | {"vla_act"}
    elif simulator.get("task") in {"t08", "long_horizon.causal_dual_flexiv_t08_v1"}:
        capabilities, overrides = T08.capabilities, T08.tool_overrides
    elif is_open_tabletop(config):
        capabilities, overrides = OpenTabletopBackend.capabilities, OpenTabletopBackend.tool_overrides
    else:
        capabilities = AlphaGym.capabilities
    return capabilities, overrides


def test_packaged_tool_digests_golden(golden):
    digests = {}
    for path_name, path in packaged_configs():
        config = read_packaged(path_name, path)
        suite = config.get("backend", config.get("suite"))
        capabilities, overrides = _capabilities(config, suite)
        profile = config.get("tools", {"profile": "manipulation"})
        runtime = config.get("runtime", config.get("budgets", {}))
        session = EpisodeSession(
            FakeBackend(capabilities=capabilities, tool_overrides=overrides),
            make_case(),
            profile=profile,
            max_controls_per_call=runtime.get("max_controls_per_call", 400),
        )
        resolved = resolve(profile, capabilities)
        digests[path_name] = {
            "capabilities": sorted(capabilities),
            "resolved_profile_sha256": resolved.digest,
            "tool_profile_sha256": session.tool_profile_sha256,
        }
    golden("tool_digests", digests)
