"""Bind a prepared candidate to its source search without replaying search on each seed."""

from copy import deepcopy

from ..core.digest import fingerprint


TARGET_TASK_METHODS = frozenset({"aspire", "rax"})


def preparation_role(name, requested):
    target = name in TARGET_TASK_METHODS
    if requested is None:
        # The simulator exposes the selected task. Offline work requires an
        # explicit declaration and a disjoint target when the artifact is used.
        return "task_debugging"
    if requested not in {"development", "task_debugging"}:
        raise ValueError("A preparation episode must use development or task_debugging, never scoring")
    if target and requested != "task_debugging":
        raise ValueError(f"{name} prepares a controller for the target task and requires task_debugging")
    return requested


def _case(case):
    """Ignore presentation IDs, split names and limits when checking seed isolation."""
    keys = ("environment", "suite", "task", "task_id", "init_mode", "seed")
    return {key: case[key] for key in keys if case.get(key) is not None}


def _same_task(a, b):
    return all(str(a[k]) == str(b[k]) for k in (a.keys() & b.keys()) - {"seed", "init_mode"})


def check_cases(preparation, cases):
    """Reserve all declared preparation seeds, including unused search and verification cases."""
    if not preparation:
        return
    prior = preparation.get("cases") or [
        {"seed": seed} for seed in preparation.get("seeds") or (preparation.get("metrics") or {}).get("seeds") or []
    ]
    if preparation.get("scope") == "development" and not prior:
        raise ValueError("Offline preparation requires evidence of a different task")
    for case in map(_case, cases):
        for other in prior:
            same = _same_task(case, _case(other))
            if same and preparation.get("scope") == "development":
                raise ValueError("Offline development requires a different task; use task_debugging for this task")
            if not same and preparation.get("scope") == "target_task":
                raise ValueError("Target-task preparation belongs to a different task")
            if same and "seed" in case and str(case["seed"]) == str(other.get("seed")):
                raise ValueError("Preparation and scoring seeds must be disjoint for the same task")


def provenance(config, spec, artifact, metrics, trials):
    cases = [_case(case) for case in config["cases"]]
    return {
        "scope": "target_task" if config["episode_role"] == "task_debugging" else "development",
        "source_id": config["id"],
        "harness": {"name": spec.name, "version": spec.version},
        "artifact_digest": fingerprint(artifact),
        "metrics_digest": fingerprint(metrics),
        "cases": cases,
        "seeds": [case["seed"] for case in cases if "seed" in case],
        "episode_ids": [row["episode_id"] for row in trials],
        "reset_digests": [row["reset_digest"] for row in trials if row.get("reset_digest")],
    }


def _verify_trials(source, trials, metrics):
    role = "development" if source["scope"] == "development" else "task_debugging"
    if not source.get("source_id") or not isinstance(trials, list) or len(trials) != metrics.get("trials"):
        raise ValueError("Missing preparation trial evidence")
    ids = [trial.get("episode_id") for trial in trials]
    resets = [trial.get("reset_digest") for trial in trials]
    if (
        not all(ids)
        or not all(resets)
        or len(set(ids)) != len(ids)
        or ids != source.get("episode_ids")
        or resets != source.get("reset_digests")
    ):
        raise ValueError("Preparation evidence does not match its episode IDs and realized resets")
    for trial in trials:
        if (
            trial.get("experiment_id") != source["source_id"]
            or trial.get("episode_role") != role
            or _case(trial["case"]) not in source["cases"]
        ):
            raise ValueError("Prepared episode evidence disagrees with its source, cases or role")


def bind_prepared(prepared, spec, cases):
    """Accept a JSON round-trip of run_development's output and detect accidental substitutions."""
    source = deepcopy(prepared.get("provenance"))
    if not source or source.get("scope") not in {"target_task", "development"}:
        raise ValueError("Use the complete preparation result, including its provenance")
    if source.get("harness") != {"name": spec.name, "version": spec.version}:
        raise ValueError("Prepared candidate belongs to a different harness or version")
    if spec.name in TARGET_TASK_METHODS and source["scope"] != "target_task":
        raise ValueError("The frozen controller requires target-task preparation")
    for key in ("artifact", "metrics"):
        if prepared.get(key) is None or source.get(key + "_digest") != fingerprint(prepared[key]):
            raise ValueError(f"Prepared {key} no longer matches its digest")
    _verify_trials(source, prepared.get("trials"), prepared["metrics"])
    check_cases(source, cases)
    return deepcopy(prepared["artifact"]), {
        **source,
        "artifact_id": source["artifact_digest"],
        "metrics": deepcopy(prepared["metrics"]),
    }
