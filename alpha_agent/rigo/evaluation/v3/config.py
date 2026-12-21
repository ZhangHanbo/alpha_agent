"""Resolve one immutable simulation schedule for the native and Studio hosts."""

from copy import deepcopy
from uuid import uuid4

from jsonschema import Draft202012Validator

from alpha_agent_sdk.contracts.harness import require_active_harness
from alpha_agent_sdk.contracts.v3 import HARNESS_V3, ExperimentConfigV3, HarnessSpecV3

from ...core.digest import fingerprint

_SCHEMA = ExperimentConfigV3.schema()
_REQUEST = Draft202012Validator(_SCHEMA)
_LIMITS = {k: rule["default"] for k, rule in _SCHEMA["properties"]["limits"]["properties"].items() if "default" in rule}


def _object(value, field, keys=None):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    if keys is not None and (extra := value.keys() - keys):
        raise ValueError(f"Unknown {field} fields: {sorted(extra)}")
    return value


def _count(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"Invalid {name}: expected an integer >= {0 if zero else 1}")
    return value


def _merge(defaults, overrides):
    result = deepcopy(defaults)
    for key, value in overrides.items():
        result[key] = (
            _merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
        )
    return result


def resolve_method(method, factories):
    _object(method, "harness", {"name", "settings"})
    name = method.get("name")
    require_active_harness(name)
    if not isinstance(name, str) or name not in factories:
        raise ValueError(f"Unknown or unauthorized V3 harness: {name}")
    instance = factories[name]()
    spec = instance.describe()
    if not isinstance(spec, HarnessSpecV3) or spec.name != name or not callable(getattr(instance, "run_trial", None)):
        raise ValueError(f"Invalid V3 registration for {name}")
    settings = _merge(spec.default_settings, _object(method.get("settings", {}), "harness.settings"))
    for values in [settings, settings.get("rsi", {})]:
        if isinstance(values, dict) and values.keys() & (
            {"max_debug_trials", "num_test_trials", "revision_limits", "max_revisions_per_episode"}
        ):
            raise ValueError("Public budgets must be set in evaluation, outside harness.settings")
    validator = Draft202012Validator(spec.settings_schema)
    error = next(validator.iter_errors(settings), None)
    if error:
        raise ValueError(f"Invalid {name} settings at {error.json_path}: {error.message}")
    return spec, {
        "name": name,
        "label": spec.label or name,
        "version": spec.version,
        "implementation": spec.implementation,
        "settings": settings,
    }


def _evaluation(raw, spec):
    profile = raw.get("profile", "method_default")
    if raw.get("sequential") and not raw.get("continual"):
        raise ValueError("Sequential learning requires continual=true")
    test = _count(raw.get("num_test_trials", spec.default_test_trials), "num_test_trials")
    debug = _count(raw.get("max_debug_trials", spec.default_debug_trials), "max_debug_trials", zero=True)
    if profile == "direct":
        debug = 0
    budgets = raw.get("budgets", [debug])
    if "budgets" in raw and profile != "budget_matched":
        raise ValueError("A budget sequence requires the budget_matched profile")
    for budget in budgets:
        _count(budget, "budget", zero=True)
    if "budgets" in raw and "max_debug_trials" in raw and max(budgets) > debug:
        raise ValueError("Budget sequence exceeds max_debug_trials")
    return {
        "profile": profile,
        "num_test_trials": test,
        "max_debug_trials": max(budgets),
        "budgets": budgets,
        "continual": raw.get("continual", False),
        "sequential": raw.get("sequential", False),
    }


def _limits(raw):
    limits = {**_LIMITS, **raw}
    for key, value in limits.items():
        if key.endswith("_wall_s"):
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"Invalid {key}")
        else:
            _count(value, key, zero=key == "max_task_model_calls")
    return limits


def _seeded(task, spec, debug_budget, num_test):
    if any(key in task for key in ("debug_case_ids", "test_case_ids", "cases", "partition")):
        raise ValueError("Case IDs and partitions require a benchmark resolver")
    debug = task.get("debug_seeds", list(range(max(51, num_test + 1), max(51, num_test + 1) + debug_budget)))
    test = task.get("test_seeds", list(range(1, num_test + 1)))

    def case(seed):
        return {
            "environment": task["environment"],
            "task": task["task"],
            "seed": seed,
            "init_mode": task.get("init_mode", "seeded"),
        }

    return {"debug_cases": [case(seed) for seed in debug], "test_cases": [case(seed) for seed in test]}


def _initialization(case):
    if not isinstance(case, dict):
        raise ValueError("Expected a case object")
    for field in ("case_id", "id", "seed"):
        if case.get(field) is not None:
            return field, case[field]
    return "initialization", fingerprint(case)


def _task(task, spec, evaluation, resolve_cases, backend):
    environment = task["environment"]
    supported = spec.supported_environments
    if supported and not (
        environment in supported or "*" in supported or ("alphagym" in supported and backend == "native")
    ):
        raise ValueError(f"{spec.name} does not support environment {environment}")
    if not isinstance(task.get("task"), str) or not task["task"].strip() or task["task"] != task["task"].strip():
        raise ValueError("Each task needs a task identifier")
    for role in ("debug", "test"):
        for seed in task.get(f"{role}_seeds", ()):
            _count(seed, f"{role}_seeds", zero=True)
    budget, n = evaluation["max_debug_trials"], evaluation["num_test_trials"]
    resolved = {**task, **resolve_cases(task, spec, budget, n)}
    debug, tests = resolved["debug_cases"], resolved["test_cases"]
    if len(tests) != n or len(debug) > budget:
        raise ValueError("Resolved case counts must respect max_debug_trials and match num_test_trials")
    seen = set(map(_initialization, tests))
    if len(seen) != n or seen.intersection(map(_initialization, debug)):
        raise ValueError("Use distinct test layouts disjoint from debug layouts")
    return resolved


def validate_request(config):
    """Validate the public shape before asking optional deployments to resolve inputs."""
    error = next(_REQUEST.iter_errors(config), None)
    if error:
        raise ValueError(f"Invalid V3 experiment at {error.json_path}: {error.message}")


def plan_experiment(config: dict, *, factories, resolve_cases=None) -> dict:
    """Resolve defaults and validate the full schedule before any simulation is started."""
    config = deepcopy(_object(config, "experiment"))
    config.setdefault("contract", HARNESS_V3)
    validate_request(config)
    backend = config.get("backend", "native")
    identity = config.get("id", uuid4().hex)
    spec, method = resolve_method(config.get("harness"), factories)
    evaluation = _evaluation(config.get("evaluation", {}), spec)
    effective = {
        "contract": HARNESS_V3,
        "backend": backend,
        "harness": method,
        "evaluation": evaluation,
        "limits": _limits(config.get("limits", {})),
    }
    for key in ("model", "tools", "experience", "library_digest"):
        if config.get(key) is not None:
            effective[key] = config[key]
    scheduled = []
    seen = set()
    for task in config["tasks"]:
        if "artifact" in config:
            task.setdefault("artifact", config["artifact"])
        item = _task(task, spec, evaluation, resolve_cases or _seeded, backend)
        key = item["environment"], item["task"]
        if key in seen:
            raise ValueError("Duplicate task. Specify its layouts in a single task entry")
        seen.add(key)
        scheduled.append(item)
    effective["tasks"] = scheduled
    for key in ("experience", "library_digest"):
        pinned = {task[key] for task in scheduled if task.get(key)}
        if len(pinned) > 1:
            raise ValueError("Use a single starting experience snapshot per experiment")
        if pinned:
            effective[key] = pinned.pop()
    digest = fingerprint(effective)
    for i, task in enumerate(scheduled):
        task["id"] = fingerprint([identity, digest, i])[:32]
    return {**effective, "id": identity, "config_digest": digest}
