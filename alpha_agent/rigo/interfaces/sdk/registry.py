"""Thin bindings to existing registries. No plugin imports or model traffic on discovery."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

from ...app.config import local_settings
from ...app.harnesses import api_client, api_profile_names, describe
from ...app.plugins.catalog import PluginCatalog, inspect_wheel
from ...app.station import observe_station
from ...evaluation.learned import TOOLS as builtin_tools
from ...core.jsonio import read_json
from ...runtime.tools.bindings import DEFAULT_PROFILES, receipt_schema
from ...runtime.tools.definitions import REGISTRY


def deployed_catalog(local):
    machine, _ = local_settings(local)
    return catalog(environments=machine.get("evaluation_workers", {}))


def catalog(*, environments=()):
    """The core reference is independent of optional packages installed in the host."""
    return [
        deepcopy(
            {
                **item.schema,
                "version": item.version,
                "postconditions": list(item.postconditions),
                "frame": item.default_frame,
                "units": list(item.units),
                "effect": item.effect.value,
                "group": item.group,
                "provider": item.provider,
                "control_limit_arg": item.control_limit_arg,
                "requires": [item.provider] if item.provider else [],
                "returns": receipt_schema(item.name),
            }
        )
        for item in REGISTRY.values()
        if item.environment is None or item.environment in environments
    ] + [
        {
            "provider": None,
            "postconditions": [],
            "returns": {"type": "object"},
            "group": "learned",
            **factory().describe(),
        }
        for factory in builtin_tools.values()
    ]


def harnesses():
    return [*DEFAULT_PROFILES, "rpent"]


def describe_harness(name):
    if name == "rpent":
        return {
            "kind": name,
            "entry": "alpha_agent.harness.runner.HarnessWrapper",
            "requires": ["rigo_config", "method"],
        }
    return describe(name)


def models(local):
    return api_profile_names(local)


def model(name, local):
    return api_client(name, local=local)


def completion(client, messages, tools, tool_choice):
    start = monotonic()
    result = client.complete(messages, tools=tools, tool_choice=tool_choice)
    return dict(
        text=result.text,
        tool_calls=list(result.tool_calls),
        usage=result.usage,
        model=result.model,
        identity=client.identity,
        latency_s=monotonic() - start,
        cost=result.usage.get("cost"),
    )


def inspect(path):
    wheel = inspect_wheel(Path(path))
    return {**wheel.identity, "manifest": wheel.spec.model_dump(mode="json"), "entry": wheel.entry}


def plugins(local):
    return PluginCatalog(local)


async def station(config, output, episodes):
    if type(episodes) is not int or episodes not in (1, 2):
        raise ValueError("Use one diagnostic episode or two consecutive read-only episodes")
    values = read_json(Path(config)) if isinstance(config, str | Path) else config
    report = await observe_station(values, output=Path(output), doctor=episodes == 1)
    return {
        **report,
        "ready": report["status"] == "OBSERVE_READY",
        "blockers": [report["blocker"]] if report.get("blocker") else [],
        "evidence": str(Path(output) / "ready.json"),
    }
