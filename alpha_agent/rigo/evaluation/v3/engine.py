"""Run an effective V3 schedule. Only the task owner may request a fresh scene."""

from copy import deepcopy
from time import monotonic

from ...core.digest import fingerprint
from ..experiment import _update
from .reports import aggregate, learning_point
from .task import TaskRun


def _commit(branch, run, sequential):
    """Commit after the last test. No test in this task can observe another test."""
    supported = run.record.get("harness", {}).get("supports_continual_learning", False)
    run.record["experience_mode"] = "frozen" if not supported else "sequential" if sequential else "debug_only"
    start = monotonic()
    initial = branch[-1]["entries"]
    for row in run.trials:
        if row["role"] == "test" and not sequential:
            continue
        if not supported or not row["autonomous"] or row["status"] != "completed":
            continue
        _update(branch, row, None)
        revision = branch[-1]
        revision["trial_id"] = revision.pop("episode_id")
        revision.update(task_id=run.task["id"], role=row["role"])
        run.event("experience.updated", revision)
    run.record["final_experience_digest"] = branch[-1]["digest"]
    run.record["experience_update_s"] = monotonic() - start
    run.record["learning"] = learning_point(run, initial, branch[-1]["entries"])
    return run.record["experience_update_s"]


def _schedule(plan, budgets):
    for index, base in enumerate(plan["tasks"]):
        for budget in budgets if index % 2 == 0 else reversed(budgets):
            item = deepcopy(base)
            item["base_id"] = base["id"]
            item["debug_cases"] = base["debug_cases"][:budget]
            if len(budgets) > 1:
                item["id"] = f"{base['id']}-b{budget}"
            yield item, budget


def run_experiment(plan, *, bindings, emit=None, cancelled=None):
    """Execute each actual initialization once. Identifiers in the plan belong to this run."""
    emit = emit or (lambda kind, data: None)
    cancelled = cancelled or (lambda: False)
    options = plan["evaluation"]
    budgets = options.get("budgets") or [options["max_debug_trials"]]
    continual = options.get("continual", False)
    sequential = options.get("sequential", False)
    tasks = []
    branches = {}
    for task, budget in _schedule(plan, budgets):
        if cancelled():
            break
        started = monotonic()
        try:
            bound = bindings(deepcopy(task))
        except Exception as exc:
            # A later provider outage cannot erase earlier judgments or create a fake trial.
            bound = {"binding_error": str(exc) or type(exc).__name__, "history": None if task.get("artifact") else []}
        snapshot = deepcopy(bound.get("experience") or {})
        # Match a frozen counterfactual against the original library, before a private branch is read.
        control_digest = fingerprint(
            {
                "resources": {
                    key: plan.get(key)
                    for key in ("backend", "limits", "tools", "model", "experience", "library_digest")
                },
                "library": snapshot,
                "artifact": bound.get("artifact"),
                "budget": budget,
                "task": {k: v for k, v in task.items() if k not in {"id", "base_id"}},
            }
        )
        if continual and not bound.get("binding_error"):
            branch = branches.setdefault(
                str(budget), [{"entries": snapshot, "digest": fingerprint(snapshot), "status": "initial"}]
            )
            snapshot = branch[-1]["entries"]
        run = TaskRun(plan, task, budget, bound, snapshot, emit, cancelled, started).execute()
        run.record["control_digest"] = control_digest
        elapsed = (
            _commit(branches[str(budget)], run, sequential)
            if continual and not cancelled() and not bound.get("binding_error")
            else 0.0
        )
        tasks.append(run.seal(elapsed))
        if run.record["status"] == "cancelled":
            break
    statistics = aggregate(plan, tasks)
    status = "completed" if all(group["complete"] for group in statistics["groups"]) else "incomplete"
    if cancelled() or any(t["status"] == "cancelled" for t in tasks):
        status = "cancelled"
    return {
        "id": plan["id"],
        "contract": "rigo.harness/v3",
        "status": status,
        "tasks": tasks,
        **statistics,
        "branches": branches,
        "continual": continual,
        "sequential": sequential,
        "config_digest": plan.get("config_digest"),
        "harness": plan["harness"],
    }
