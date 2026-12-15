"""Both kinds of autonomous trial enter the primary rate. Missing evidence never means zero."""

from math import ceil
from statistics import mean
from copy import deepcopy

from ...core.digest import fingerprint
from ..metrics import _total


def _ratio(total, n):
    return total / n if n and total is not None else None


def _p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1] if values else None


def success(row):
    return row.get("task_success") is True and row.get("status") == "completed" and row.get("autonomous") is True


def summarize(
    rows,
    expected,
    *,
    overhead_s: float | None = 0.0,
    overhead_usd: float | None = 0.0,
    overhead_calls: float | None = 0,
    known=True,
    complete=True,
):
    n = len(rows)
    scored = sum(type(t.get("task_success")) is bool for t in rows)
    tests = [t for t in rows if t["role"] == "test"]
    test_count = len(tests)
    test_known = all(type(t.get("task_success")) is bool for t in tests)
    test_successes = sum(success(t) for t in tests)
    successes = sum(success(t) for t in rows)
    seconds = _total([*rows, {"online_s": overhead_s}], "online_s") if known else None
    costs = _total([*rows, {"cost_usd": overhead_usd}], "cost_usd") if known else None
    visible = sum(t.get("evidence_complete") is True for t in rows)
    severity = sum(
        t.get("severity") in {"critical", "recoverable"} or t.get("quality") == "clean_success" for t in rows
    )
    rankable = known and complete and bool(n) and test_count == expected and scored == n
    values = {
        "overall_sr": _ratio(successes, n) if known and scored == n else None,
        "test_sr": _ratio(test_successes, test_count) if test_known else None,
        "end_to_end_sr": _ratio(test_successes, expected) if test_known else None,
        "total_trials": n,
        "debug_trials": n - test_count,
        "observed_trials": n,
        "test_trials": test_count,
        "planned_test_trials": expected,
        "successes": successes,
        "test_successes": test_successes,
        "scored": scored,
        "score_coverage": _ratio(scored, n),
        "quality_coverage": _ratio(visible, n),
        "severity_coverage": _ratio(severity, n),
        "quality_rankable": rankable and visible == n,
        "rankable": rankable,
        "controls": _ratio(_total(rows, "controls"), n),
        "online_s": _ratio(seconds, n),
        "total_online_s": seconds,
        "p95_online_s": _p95([r["online_s"] for r in rows]) if seconds is not None else None,
        "cost_per_success_s": _ratio(seconds, successes) if scored == n else None,
        "cost_per_test_success_s": _ratio(seconds, test_successes) if test_known else None,
        "total_online_usd": costs,
        "cost_per_success_usd": _ratio(costs, successes) if scored == n else None,
        "cost_per_test_success_usd": _ratio(costs, test_successes) if test_known else None,
        "critical_failure_rate": _ratio(sum(t.get("severity") == "critical" for t in rows), n) if severity else None,
        "clean_success_rate": _ratio(sum(t.get("quality") == "clean_success" for t in rows), n),
        "recovered_success_rate": _ratio(sum(t.get("quality") == "recovered_success" for t in rows), n),
        "recovery_attempts": _total(rows, "recovery_attempts"),
        "recovery_s": _total(rows, "recovery_s"),
        "recovery_steps": _total(rows, "recovery_steps"),
        "recovery_cost_usd": _total(rows, "recovery_cost_usd"),
        "model_calls": _total([*rows, {"model_calls": overhead_calls}], "model_calls"),
        "calls": _total(rows, "calls"),
    }
    if not visible and not any(t.get("quality") == "recovered_success" for t in rows):
        values.update(clean_success_rate=None, recovered_success_rate=None)
    if not visible and not any(t.get("recovery_attempts") for t in rows):
        values.update(recovery_attempts=None, recovery_s=None, recovery_steps=None, recovery_cost_usd=None)
    if not known:
        # The deployment-only view remains available. A missing history is not evidence of zero trials.
        allowed = {
            "rankable",
            "quality_rankable",
            "test_trials",
            "test_successes",
            "planned_test_trials",
            "test_sr",
            "end_to_end_sr",
            "observed_trials",
            "scored",
        }
        values = {name: value if name in allowed else None for name, value in values.items()}
    return values


def group_summary(tasks, *, complete):
    if not tasks:
        return {}
    if len(tasks) == 1:
        return {**tasks[0]["summary"], "rankable": tasks[0]["summary"]["rankable"] and complete}
    summaries = [task["summary"] for task in tasks]
    totals = (
        "total_trials",
        "observed_trials",
        "debug_trials",
        "test_trials",
        "scored",
        "successes",
        "test_successes",
        "planned_test_trials",
        "total_online_s",
        "total_online_usd",
        "recovery_attempts",
        "recovery_steps",
        "model_calls",
        "calls",
    )
    result = {}
    for name in summaries[0]:
        values = [item[name] for item in summaries]
        if name.endswith("rankable"):
            result[name] = complete and all(values)
        elif name in totals:
            result[name] = _total(summaries, name)
        else:
            result[name] = mean(values) if None not in values else None
    rows = [t for task in tasks for t in task["trials"]]
    result["pooled"] = summarize(
        rows,
        result["planned_test_trials"],
        known=all(task["history_status"] != "unknown" for task in tasks),
        complete=result["rankable"],
        overhead_s=_total(tasks, "overhead_s"),
        overhead_calls=_total(tasks, "overhead_calls"),
        overhead_usd=_total(tasks, "overhead_usd"),
    )
    return result


def pairs(tasks, budgets):
    if len(budgets) < 2:
        return []
    ineligible = {t["id"] for t in tasks if t["history_status"] != "known"}
    by_task = {}
    for task in tasks:
        tests = [t for t in task["trials"] if t["role"] == "test"]
        by_task.setdefault(task["base_id"], {})[task["budget"]] = tests
    result = []
    keys = ("reset_digest", "model_digest", "tool_digest", "control_contract", "initial_experience_digest")
    for task_id, groups in by_task.items():
        for i in range(max(len(rows) for rows in groups.values())):
            rows = [group[i] for group in groups.values() if i < len(group)]
            reasons = []
            if any(r["task_id"] in ineligible for r in rows):
                reasons.append("ineligible_history")
            if len(rows) != len(budgets) or any(
                r.get("task_success") is None
                or not r.get("autonomous")
                or r.get("status") not in {"completed", "timeout"}
                for r in rows
            ):
                reasons.append("incomplete")
            reasons.extend(
                key
                for key in keys
                if any(not r.get(key) for r in rows) or len({fingerprint(r[key]) for r in rows}) != 1
            )
            result.append(
                {"task_id": task_id, "trial_ids": [r["id"] for r in rows], "matched": not reasons, "reasons": reasons}
            )
    return result


def history_for(binding, budget):
    """Deduplicate same-source evidence and charge its attempts before scheduling new search."""
    source = binding.get("history", None if binding.get("artifact") else [])
    records = {}
    for trial in source or ():
        key = trial["id"]
        if trial.get("role") != "debug":
            raise ValueError("Only prior debug evidence is transferable")
        if key in records and trial != records[key]:
            raise ValueError("Conflicting historical records for one trial")
        records[key] = trial
    history = [{**deepcopy(t), "historical": True} for t in records.values()]
    required = ("task_success", "status", "autonomous", "online_s", "reset_digest")
    if source is None or any(any(t.get(key) is None for key in required) for t in history):
        return history, "unknown"
    return history, "over_budget" if len(history) > budget else "known"


def learning_point(run, initial, final):
    """Private branch changes are measurable. Exposure alone is not proof of skill reuse."""
    evidence = [t["outcome"].get("experience_used") for t in run.trials]
    used = [names for names in evidence if isinstance(names, list) and all(isinstance(n, str) for n in names)]
    reused = {n for names in used for n in names if n in initial}
    verified = [t for t in run.trials if t["verification"] and t["outcome"].get("experience_verified")]
    return {
        "task_id": run.task["id"],
        "start_count": len(initial),
        "end_count": len(final),
        "added_entries": sorted(final.keys() - initial.keys()),
        "changed_entries": sorted(k for k in initial.keys() & final.keys() if initial[k] != final[k]),
        "reused_entries": sorted(reused) if used else None,
        "reuse_rate": _ratio(len(reused), len(initial)) if used else None,
        "reuse_coverage": _ratio(len(used), len(run.trials)),
        "verification_pass_rate": _ratio(sum(success(t) for t in verified), len(verified)),
        # A separate frozen run at the same budget is needed to identify negative transfer.
        "negative_transfer_rate": None,
        "update_s": run.record["experience_update_s"],
    }


def curve(tasks, groups, matches):
    """Compare the shared test population only. Whole-task costs require all its tests to match."""
    if len(groups) < 2:
        return []
    eligible = {tid for pair in matches if pair["matched"] for tid in pair["trial_ids"]}
    result = []
    for group in groups:
        selected = [t for t in tasks if t["budget"] == group["budget"]]
        matched = [r for t in selected for r in t["trials"] if r["id"] in eligible]
        full = [
            t
            for t in selected
            if t["summary"]["rankable"] and all(r["id"] in eligible for r in t["trials"] if r["role"] == "test")
        ]
        metrics = group_summary(full, complete=True)
        result.append(
            {
                "budget": group["budget"],
                "matched_tasks": len(full),
                "matched_test_trials": len(matched),
                "matched_test_sr": _ratio(sum(success(t) for t in matched), len(matched)),
                **{
                    key: metrics.get(key)
                    for key in ("overall_sr", "test_sr", "online_s", "cost_per_success_s", "debug_trials")
                },
            }
        )
    return result


def _transfer_totals(rows):
    attempted = sum(r["planned_test_trials"] for r in rows)
    matched = sum(r["matched_test_trials"] for r in rows)
    wins = sum(r["control_successes"] for r in rows)
    losses = sum(r["losses"] for r in rows)
    return {
        "planned_test_trials": attempted,
        "matched_test_trials": matched,
        "coverage": _ratio(matched, attempted),
        "losses": losses,
        "control_successes": wins,
        "negative_transfer_rate": _ratio(losses, matched),
        "loss_given_success": _ratio(losses, wins),
    }


def _exclude_transfer(task, control):
    if not control:
        return "missing_control"
    if not task.get("control_digest") or task["control_digest"] != control.get("control_digest"):
        return "configuration"
    if not all(t.get("summary", {}).get("rankable") for t in (task, control)):
        return "incomplete"
    if not task.get("experience_digest") or not control.get("experience_digest"):
        return "missing_history"
    if task["experience_digest"] == control["experience_digest"]:
        return "no_transfer"
    return None


def _transfer_task(task, control, reason):
    n = task["num_test_trials"]
    active = [r for r in task["trials"] if r["role"] == "test"]
    frozen = [r for r in control["trials"] if r["role"] == "test"] if control else []
    mismatch = reason or _exclude_transfer(task, control)
    rejected = {}
    matched = wins = losses = 0
    keys = ("reset_digest", "control_contract", "tool_digest", "model_digest")
    for index in range(n):
        reject = mismatch
        if not reject and index < min(len(frozen), len(active)):
            run, base = active[index], frozen[index]
            reject = next((k for k in keys if not run.get(k) or run[k] != base.get(k)), None)
            if any(
                not t.get("autonomous")
                or type(t.get("task_success")) is not bool
                or t.get("status") not in {"completed", "timeout"}
                for t in (run, base)
            ):
                reject = "incomplete"
            if not reject:
                matched += 1
                wins += success(base)
                losses += success(base) and not success(run)
                continue
        key = reject or "incomplete"
        rejected[key] = rejected.get(key, 0) + 1
    metrics = _transfer_totals(
        [{"planned_test_trials": n, "matched_test_trials": matched, "control_successes": wins, "losses": losses}]
    )
    return {**metrics, "task_id": task["id"], "budget": task["budget"], "excluded": rejected}


def compare_transfer(continual_report, frozen_report=None):
    """Measure frozen wins lost on matched tests after receiving prior-task experience.

    Coverage includes all declared tests, even the unchanged first task. Treat missing
    controls, old reports and unlike configurations as unmeasured, never zero loss.
    """
    frozen = frozen_report or {}

    def key(task):
        return task["environment"], task["task"], task["budget"]

    controls = {key(t): t for t in frozen.get("tasks", [])}
    reason = None
    if not frozen:
        reason = "missing_control"
    elif (
        continual_report.get("continual") is not True
        or frozen.get("continual") is not False
        or continual_report.get("sequential")
        or frozen.get("sequential")
        or any(r.get("contract") != "rigo.harness/v3" for r in (continual_report, frozen))
    ):
        reason = "protocol"
    elif not continual_report.get("harness") or continual_report["harness"] != frozen.get("harness"):
        reason = "harness"
    tasks = [_transfer_task(t, controls.get(key(t)), reason) for t in continual_report["tasks"]]
    groups = [
        {"budget": b, **_transfer_totals([t for t in tasks if t["budget"] == b])}
        for b in dict.fromkeys(t["budget"] for t in tasks)
    ]
    return {**_transfer_totals(tasks), "groups": groups, "tasks": tasks}
