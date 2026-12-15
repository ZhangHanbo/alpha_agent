"""Convert only V3 schedules whose selected cases, bindings and budgets can be reproduced."""

from copy import deepcopy

from alpha_agent_sdk import HARNESS_V3, Rigo

from . import trial_evaluation as trials
from .client import _load
from .portable import CONTRACT


def _projection(schedule):
    return {
        "harness": schedule["harness"],
        "model": schedule.get("model"),
        "toolset": schedule["tools"],
        "evaluation": schedule["evaluation"],
        "limits": schedule["limits"],
        "library_digest": schedule.get("library_digest"),
        "cases": [
            {k: task.get(k) for k in ("environment", "task", "debug_cases", "test_cases", "artifact_digest")}
            for task in schedule["tasks"]
        ],
    }


def migrate(source, local=None):
    raw, path = _load(source)
    if raw.get("contract") != HARNESS_V3 or len(raw.get("tasks", [])) != 1:
        raise ValueError("Automatic migration needs a single-task V3 configuration")
    (task,) = raw["tasks"]
    if raw.get("backend") == "studio" or task.get("environment") in ("libero-pro", "robocasa") or "studio_url" in raw:
        raise ValueError(
            "Studio tools identify services. Move endpoints to local settings and select tool names explicitly"
        )
    if "cases" in task or {"library_digest", "id"} & raw.keys():
        raise ValueError("Explicit raw cases, library pins and request IDs require manual migration")
    sdk = Rigo(local=local)
    plan, context = trials.schedule(deepcopy(raw), path, local, sdk.evaluation.registry)
    if not isinstance(context, tuple):
        raise ValueError("Studio profiles cannot be migrated as native tool sets")
    cache, _, _ = context
    ((env, _, _),) = cache.values()
    tools = trials.native.native_tools(env)
    if any(item["name"] != item["tool"] or item["wrapper"] != "identity" for item in tools.evidence["bindings"]):
        raise ValueError("Tool aliases and wrappers require manual migration")
    names = [s["name"] for s in tools.specs]
    agent = {
        "harness": plan["harness"]["name"],
        "model": raw.get("model"),
        "toolset": names,
        "settings": plan["harness"]["settings"],
    }
    for field in ("experience", "artifact"):
        value = task.get(field, raw.get(field))
        if value is not None:
            agent[field] = value
    ev = dict(raw.get("evaluation", {}))
    ev["trials"] = ev.pop("num_test_trials", plan["evaluation"]["num_test_trials"])
    config = {
        "contract": CONTRACT,
        "agent": agent,
        "environment": {
            "name": task["environment"],
            **{k: v for k, v in task.items() if k not in ("environment", "artifact")},
        },
        "evaluation": {"mode": "research", **ev, **plan["limits"]},
    }
    projected = _projection({**plan, "tools": names})
    new = sdk.evaluation.preflight(config).plan.to_dict()
    if projected != _projection(new):
        raise ValueError("Migration changed the cases, component bindings or budgets")
    return config


def diff(left, right, local=None):
    sdk = Rigo(local=local)

    def inspect(source):
        raw, _ = _load(source)
        if raw.get("contract") != CONTRACT:
            raw = migrate(source, local)
        plan = sdk.evaluation.preflight(raw).plan.to_dict()
        projection = _projection(plan)
        projection["identities"] = plan["components"]
        return projection

    before, after = inspect(left), inspect(right)
    return {key: {"before": value, "after": after[key]} for key, value in before.items() if value != after[key]}
