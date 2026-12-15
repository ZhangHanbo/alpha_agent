"""Describe the resolved episode without opening a model, adapter, or output directory."""

from dataclasses import asdict

from ..runtime.session.options import SessionLimits
from .policy import session_policy


def preview_episode(config, case, task, method=None):
    runtime, ceiling = session_policy(config)
    policy = config.get("policy", {})
    budgets = {key: runtime.get(key, value) for key, value in asdict(SessionLimits()).items()}
    return {
        "task": task,
        "case_id": case["id"],
        "split": case.get("partition"),
        "method": method or policy.get("plugin") or policy.get("kind", "hold"),
        "profile": policy.get("profile"),
        "mode": runtime["mode"],
        "ceiling": ceiling,
        "budgets": asdict(SessionLimits(**budgets)),
        **{key: policy[key] for key in ("digest", "settings") if key in policy},
        **({"extensions": config["extensions"]} if config.get("extensions") else {}),
    }


def preview_batch(episodes):
    return {
        "count": len(episodes),
        "episodes": episodes,
        "totals": {
            field: sum(row["budgets"][field] for row in episodes)
            for field in ("max_calls", "max_controls", "max_wall_s", "risk_budget")
        },
    }
