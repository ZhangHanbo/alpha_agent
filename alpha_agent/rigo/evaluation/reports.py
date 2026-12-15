"""Accounting for every attempt, with a separate comparability check before pairing."""

from collections import defaultdict
from statistics import mean

from ..core.digest import fingerprint
from .metrics import _total
from .preparation import TARGET_TASK_METHODS


def _mean(rows, key):
    values = [r.get(key) for r in rows]
    return mean(values) if values and None not in values else None


def summarize(rows, limit, task_preparation=None):
    """Allocate task-specific search once to each independently deployable limit.

    Keep episode-only costs separate for frozen scoring. Missing task-preparation
    data is unknown, whereas no task preparation means zero overhead.
    """
    applies = task_preparation is not None
    prep = (task_preparation or {}).get("metrics") or {}
    prep_s = _total([prep], "elapsed_s") if applies else 0
    prep_debug_s = _total([prep], "debug_s") if applies else 0
    prep_usd = _total([prep], "cost_usd") if applies else 0
    prep_status = "none" if not applies else "unknown" if prep_s is None else "known"
    successes = sum(row["status"] == "completed" and row["task_success"] is True and row["autonomous"] for row in rows)
    measured = sum(row["task_success"] is not None for row in rows)
    seconds = sum(r["online_s"] for r in rows)
    costs = _total(rows, "cost_usd")
    total_s = seconds + prep_s if prep_s is not None else None
    total_debug_s = sum(r["debug_s"] for r in rows) + prep_debug_s if prep_debug_s is not None else None
    total_usd = costs + prep_usd if costs is not None and prep_usd is not None else None
    recoveries = [e for r in rows for e in (r["recoveries"] or ())]
    # Missing native results are not failures, but their time and costs never vanish.
    return {
        "revision_limit": limit,
        "episodes": len(rows),
        "successes": successes,
        "scored": measured,
        "success_rate": successes / len(rows) if rows and measured == len(rows) else None,
        "online_s": total_s / len(rows) if rows and total_s is not None else None,
        "debug_s": total_debug_s / len(rows) if rows and total_debug_s is not None else None,
        "revisions": _mean(rows, "revisions"),
        "total_online_s": total_s,
        "cost_per_success_s": total_s / successes if successes and total_s is not None else None,
        "cost_per_success_usd": total_usd / successes if successes and total_usd is not None else None,
        "episode_online_s": _mean(rows, "online_s"),
        "episode_debug_s": _mean(rows, "debug_s"),
        "episode_cost_per_success_s": seconds / successes if successes else None,
        "episode_cost_per_success_usd": costs / successes if successes and costs is not None else None,
        "task_preparation_s": prep_s,
        "task_preparation_debug_s": prep_debug_s,
        "task_preparation_usd": prep_usd,
        "preparation_status": prep_status,
        "controls": _mean(rows, "controls"),
        "recovery_s": _mean(rows, "recovery_s"),
        "episode_cost_usd": _mean(rows, "cost_usd"),
        "total_online_usd": total_usd,
        "calls": _mean(rows, "calls"),
        "recovery_count": len(recoveries) if any(r["recovery_s"] is not None for r in rows) else None,
        "recovered": sum(e["status"] == "recovered" for e in recoveries) if recoveries else None,
        "incomplete": sum(r["status"] != "completed" for r in rows),
    }


def _pair(rows, limits):
    rows = sorted(rows, key=lambda r: r["revision_limit"])
    reasons = []
    if [r["revision_limit"] for r in rows] != sorted(limits):
        reasons.append("incomplete")
    if any(not r["reset_digest"] or r["task_success"] is None or r["status"] != "completed" for r in rows):
        reasons.append("missing_evidence")
    if any(r["revisions"] is None for r in rows):
        reasons.append("unverifiable_revisions")
    keys = (
        "reset_digest",
        "control_contract",
        "model_digest",
        "tool_digest",
        "artifact_digest",
        "protocol_digest",
        "harness",
        "initial_experience_digest",
        "experience_digest",
    )
    reasons.extend(
        key
        for key in keys
        if (key != "artifact_digest" and any(not r.get(key) for r in rows))
        or len({fingerprint(r.get(key)) for r in rows}) > 1
    )
    result = {
        "case": rows[0]["case"],
        "episode_ids": [r["id"] for r in rows],
        "matched": not reasons,
        "reasons": reasons,
    }
    if not reasons:
        result["online_delta_s"] = rows[-1]["online_s"] - rows[0]["online_s"]
    return result


def billing_for(reports):
    """Reconcile actual inference charges across groups and repeated report exports."""
    sources, episodes = {}, {}
    unknown = False
    for report in reports:
        prep = report.get("task_preparation")
        if prep is not None:
            source = prep.get("source_id")
            if not source:
                unknown = True
            elif sources.setdefault(source, prep.get("metrics")) != prep.get("metrics"):
                raise ValueError("Conflicting metrics for one preparation source")
        for row in report["episodes"]:
            if row.get("episode_role", "scoring") == "scoring":
                previous = episodes.setdefault(row["episode_id"], row)
                if previous.get("cost_usd") != row.get("cost_usd"):
                    raise ValueError("Conflicting charges for one scoring episode")
    amounts = [*episodes.values(), *(value or {} for value in sources.values())]
    return {
        "preparation_sources": sorted(sources),
        "scoring_episodes": len(episodes),
        "cost_usd": None if unknown else _total(amounts, "cost_usd"),
    }


def report_for(rows, limits, *, task_preparation=None, comparison=None):
    groups = defaultdict(list)
    cases = defaultdict(list)
    for row in rows:
        if row.get("episode_role", "scoring") != "scoring":
            continue
        if (
            task_preparation is None
            and row.get("artifact_digest")
            and row.get("harness", {}).get("name") in TARGET_TASK_METHODS | {"sym-ex"}
        ):
            task_preparation = {"scope": "target_task", "artifact_id": row["artifact_digest"], "metrics": None}
        groups[row["revision_limit"]].append(row)
        cases[fingerprint(row["case"])].append(row)
    pairs = [_pair(records, limits) for records in cases.values()] if len(limits) > 1 else []
    matched = [p for p in pairs if p["matched"]]
    comparison = comparison or ("revision_budget" if len(limits) > 1 else "single")
    return {
        "comparison": comparison,
        "billing": billing_for([{"task_preparation": task_preparation, "episodes": rows}]),
        "task_preparation": task_preparation,
        "summary": [summarize(groups[limit], limit, task_preparation) for limit in limits],
        "pairs": pairs,
        "paired_online_delta_s": mean(p["online_delta_s"] for p in matched)
        if matched and comparison == "revision_budget"
        else None,
        "paired_count": len(matched),
    }
