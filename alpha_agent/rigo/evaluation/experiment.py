"""One explicit schedule shared by Studio and Python callers. Holds no global experiment state."""

from copy import deepcopy
from dataclasses import asdict
import json
from time import monotonic
from uuid import uuid4

from ..core.digest import fingerprint
from .episode import Episode, _diff
from .preparation import bind_prepared, check_cases
from .protocol import Halt, Limits, harness_spec
from .reports import report_for


def _run(host, config, harness_factory, model_factory, experience):
    row = host.row
    try:
        host.drive(config, harness_factory, model_factory, experience)
    except Halt as stop:
        row["termination_reason"] = stop.reason
    except Exception as exc:
        row.update(status="failed", error=str(exc), termination_reason="execution_error")
    finally:
        try:
            host.finalize()
        except Exception as exc:
            row.update(status="failed", error=str(exc), termination_reason="finalization_error", task_success=None)
    if host.cancelled() or row["termination_reason"] == "cancelled":
        row.update(status="cancelled", termination_reason="cancelled", autonomous=False)
    elif row["online_s"] > host.limits.max_wall_s:
        row.update(status="timeout", termination_reason="wall_s_budget")
    elif row["calls"] > host.limits.max_calls or row["controls"] > host.limits.max_controls:
        row.update(status="failed", termination_reason="backend_exceeded_budget", task_success=None)
    elif row["status"] == "running":
        row["status"] = "completed"
    row["protocol_digest"] = fingerprint(
        {
            "protocol": config.get("protocol", "research"),
            "settings": config.get("settings", {}),
            "tools": config.get("tools"),
            "model": config.get("model"),
            "control_contract": config.get("control_contract"),
            "limits": {k: v for k, v in asdict(host.limits).items() if k != "max_revisions_per_episode"},
            "continual": config.get("continual", False),
        }
    )


def run_single(
    config,
    *,
    case,
    limit,
    backend_factory,
    harness_factory,
    model_factory,
    tools,
    artifact=None,
    experience=None,
    emit=None,
    cancelled=None,
):
    """Run exactly one episode in its assigned role. Its executable budget spans every reset and model turn."""
    host = Episode(config, case, limit, backend_factory, tools, artifact, emit, cancelled)
    snapshot = deepcopy(experience or {})
    host.row["experience_digest"] = fingerprint(snapshot)
    host.row["initial_experience_digest"] = config.get("initial_experience_digest", host.row["experience_digest"])
    _run(host, config, harness_factory, model_factory, snapshot)
    host.event("episode.completed", host.row)
    return host.row


def _as_text(value):
    return value if isinstance(value, str) else json.dumps(value, allow_nan=False, indent=2, sort_keys=True)


def _update(branch, row, emit):
    entries = branch[-1]["entries"]
    started = monotonic()
    revision = {"episode_id": row["id"], "parent_digest": branch[-1]["digest"]}
    try:
        if problem := row["outcome"].get("experience_error"):
            raise ValueError(problem)
        update = row["outcome"].get("experience_update", {})
        if not isinstance(update, dict) or any(not isinstance(k, str) or not k for k in update):
            raise ValueError("Expected a named experience mapping")
        values = {**entries, **deepcopy(update)}
        digest = fingerprint(values)
        diffs = {
            name: _diff(_as_text(entries.get(name, "")), _as_text(value))
            for name, value in update.items()
            if name not in entries or entries[name] != value
        }
        revision.update(entries=values, digest=digest, diff=diffs, status="updated" if diffs else "unchanged")
    except (TypeError, ValueError, RecursionError) as exc:
        revision.update(entries=entries, digest=branch[-1]["digest"], diff={}, status="failed", error=str(exc))
    revision["elapsed_s"] = monotonic() - started
    branch.append(revision)
    if emit:
        emit(
            "experience.updated",
            deepcopy({**revision, "experiment_id": row["experiment_id"], "revision_limit": row["revision_limit"]}),
        )


def _limits(config, revisable):
    settings = config.get("settings", {})
    if not isinstance(settings, dict) or not isinstance(settings.get("rsi", {}), dict):
        raise ValueError("Expected objects for settings and settings.rsi")
    for data in (settings, settings.get("rsi", {})):
        if {"max_revisions_per_episode", "revision_limits"} & data.keys():
            raise ValueError("Use top-level revision_limits and settings.rsi.max_submissions for evaluation")
    if "revision_limits" in config and "max_revisions_per_episode" in config:
        raise ValueError("Supply only revision_limits or max_revisions_per_episode")
    limits = config.get("revision_limits")
    if limits is None:
        maximum = config.get("max_revisions_per_episode", 2 if revisable else 0)
        if type(maximum) is not int or maximum < 0:
            raise ValueError("Expected a nonnegative revision limit")
        limits = [0, maximum] if maximum else [0]
    if (
        not isinstance(limits, list | tuple)
        or not limits
        or any(type(value) is not int or value < 0 for value in limits)
    ):
        raise ValueError("Expected nonnegative integer revision_limits")
    if len(set(limits)) != len(limits) or len(limits) > 2:
        raise ValueError("Select one or two distinct revision limits")
    if config.get("protocol") == "native" and len(limits) > 1:
        raise ValueError("Native one-look protocols allow one group")
    return list(limits)


def _schedule(config, *, revisable):
    cases = config["cases"]
    limits = _limits(config, revisable)
    if not cases or not all(isinstance(case, dict) for case in cases):
        raise ValueError("Select explicit cases")
    seen = set()
    for case in cases:
        identity = {k: v for k, v in case.items() if k not in {"label", "id", "horizon", "split", "partition"}}
        digest = fingerprint(identity or case)
        if digest in seen:
            raise ValueError("Duplicate case")
        seen.add(digest)
        for limit in limits:
            Limits.resolve(config, limit, case)
    return cases, limits


def run_experiment(
    config,
    *,
    backend_factory,
    harness_factory,
    model_factory,
    tools,
    artifact=None,
    prepared=None,
    experience=None,
    emit=None,
    cancelled=None,
):
    """Score independent episodes. Pass prepared=run_development(...) to attach the source costs."""
    config = deepcopy(config)
    config.setdefault("id", uuid4().hex)
    template = harness_factory()
    spec = harness_spec(template)
    frozen = artifact is not None or prepared is not None
    revisable = spec.get("supports_debugging", False) and not (frozen and spec["name"] == "capx")
    cases, limits = _schedule(config, revisable=revisable)
    if spec["name"] == "agentic_libero":
        from cap_harness.hosted.v2 import validate_settings

        validate_settings(config.get("settings", {}), simulation=True)
    if config.get("continual") and (not spec.get("supports_continual_learning") or (frozen and not revisable)):
        raise ValueError("Continual evaluation requires an online method that can update experience")
    comparison = ("revision_budget" if revisable else "repeatability") if len(limits) > 1 else "single"
    offline = None
    if prepared is not None:
        if artifact is not None or config.get("task_preparation") is not None:
            raise ValueError("Supply prepared alone, without a second artifact or manual task_preparation")
        artifact, evidence = bind_prepared(prepared, template.describe(), cases)
        if evidence["scope"] == "target_task":
            config["task_preparation"] = evidence
        else:
            offline = evidence
    else:
        if config.get("task_preparation") is not None and config["task_preparation"].get("scope") != "target_task":
            raise ValueError("Manual task_preparation requires scope=target_task")
        check_cases(config.get("task_preparation"), cases)
    continual = config.get("continual", False)
    initial = deepcopy(experience or {})
    config["initial_experience_digest"] = fingerprint(initial)
    branches = {
        str(limit): [
            {
                "digest": config["initial_experience_digest"],
                "entries": deepcopy(initial),
                "elapsed_s": 0,
                "diff": {},
                "episode_id": None,
                "status": "initial",
            }
        ]
        for limit in limits
    }
    rows = []
    order = [(case, limit) for i, case in enumerate(cases) for limit in (limits if i % 2 == 0 else limits[::-1])]
    for case, limit in order:
        if cancelled and cancelled():
            break
        branch = branches[str(limit)]
        row = run_single(
            config,
            case=case,
            limit=limit,
            backend_factory=backend_factory,
            harness_factory=harness_factory,
            model_factory=model_factory,
            tools=tools,
            artifact=artifact,
            experience=branch[-1]["entries"],
            emit=emit,
            cancelled=cancelled,
        )
        rows.append(row)
        if row["status"] == "cancelled":
            break
        if continual and row["status"] == "completed" and row["harness"].get("supports_continual_learning"):
            _update(branch, row, emit)
    cancelled_run = len(rows) != len(order) or any(r["status"] == "cancelled" for r in rows)
    status = (
        "cancelled" if cancelled_run else "failed" if any(r["status"] != "completed" for r in rows) else "completed"
    )
    return {
        "contract": "rigo.harness/v2",
        "id": config["id"],
        "status": status,
        "protocol": config.get("protocol", "research"),
        "continual": continual,
        "episodes": rows,
        "branches": branches if continual else {},
        "expected": len(order),
        "revision_limits": limits,
        **({"offline_preparation": offline} if offline else {}),
        **report_for(rows, limits, task_preparation=config.get("task_preparation"), comparison=comparison),
    }
