"""Dispatch immutable v2 schedules. Only the host may choose a backend or a scoring role."""

from collections.abc import Iterable
from dataclasses import fields, replace
from pathlib import Path
from uuid import uuid4

from alpha_agent_sdk.contracts import ExperimentConfig, HARNESS_V2, HARNESS_V3
from alpha_agent_sdk.contracts.harness import require_active_harness

from ...core.digest import fingerprint
from ...core.jsonio import compact_json, json_value, read_json, write_new_json
from ...evaluation.evidence import compare as compare, verify as verify
from ...evaluation import Limits, billing_for as billing_for
from .client import _load, _output


def is_builtin(name):
    from ...evaluation.v3.adapters import builtin_factories

    return name in builtin_factories()


def _selection(values, name, expected):
    if not isinstance(values, Iterable) or isinstance(values, str | bytes | dict):
        raise ValueError(f"Expected a sequence of {name}")
    items = list(values)
    if not items or any(type(item) is not expected for item in items) or len(set(items)) != len(items):
        raise ValueError(f"Select distinct, nonempty {name}")
    return items


def _inputs(raw, path, overrides):
    if not isinstance(raw, dict):
        raise ValueError("Expected a v2 experiment object")
    unknown = set(raw) - {field.name for field in fields(ExperimentConfig)}
    if unknown:
        raise ValueError(f"Unknown v2 fields {sorted(unknown)}. Use top-level revision_limits")
    data = {**raw, **overrides}
    for name, expected in (("seeds", int), ("case_ids", str), ("revision_limits", int)):
        if data.get(name) is not None:
            data[name] = _selection(data[name], name, expected)
    if data.get("case_ids") and data.get("seeds"):
        raise ValueError("Select seeds or case_ids, not both")
    if not data.get("harness"):
        raise ValueError("A v2 experiment requires a harness name")
    config = ExperimentConfig(**data)
    _validate(config)
    return config, path


def _validate(config):
    if config.contract != HARNESS_V2 or config.backend not in ("native", "studio"):
        raise ValueError("Select rigo.harness/v2 with the native or studio backend")
    for name in ("environment", "harness", "model", "task"):
        value = getattr(config, name)
        if value is None and name in ("model", "task"):
            continue
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ValueError(f"Expected a named {name}")
    require_active_harness(config.harness)
    if config.environment.startswith("real."):
        raise ValueError("v2 evaluation accepts simulation only")
    if type(config.continual) is not bool or not isinstance(config.settings, dict):
        raise ValueError("Expected boolean continual and an object for settings")
    rsi = config.settings.get("rsi", {})
    if not isinstance(rsi, dict) or any(
        key in data for data in (config.settings, rsi) for key in ("max_revisions_per_episode", "revision_limits")
    ):
        raise ValueError("Use top-level revision_limits for v2. A harness cannot set its own budget")
    if config.revision_limits is not None and len(config.revision_limits) > 2:
        raise ValueError("Select one or two distinct revision_limits")
    for limit in config.revision_limits or [0]:
        Limits.resolve(config.to_dict(), limit, {})


def _digest(row):
    # The run directory can be moved. All evidence and the binding travel together.
    return fingerprint({k: value for k, value in row.items() if k not in {"output", "digest"}})


def _prepared(value, config):
    if value is None:
        return None
    if not isinstance(value, dict):
        path = Path(value).expanduser()
        value = read_json(path / "prepared.json" if path.is_dir() else path)
    if not isinstance(value, dict) or value.get("digest") != _digest(value):
        raise ValueError("Preparation result digest mismatch")
    if (
        value.get("contract") != HARNESS_V2
        or value.get("status") != "completed"
        or value.get("backend") != config.backend
        or value.get("role") not in {"task_debugging", "development"}
        or not value.get("artifact")
    ):
        raise ValueError("Expected a completed v2 preparation for this backend")
    return value


class RunFiles:
    """Reserve a fresh directory before dispatch. Keep a recoverable event log on failure."""

    def __init__(self, output, config, role):
        self.id = uuid4().hex
        self.root = _output(output if output is not None else Path("outputs/evaluation") / self.id)
        self.role = role
        self.config = config
        self.seq = 0

    def begin(self, bindings, cases, prepared):
        self.binding = fingerprint(bindings)
        if prepared and prepared["binding_digest"] != self.binding:
            raise ValueError("Experiment components differ from the preparation binding digest")
        self.root.mkdir(parents=True, exist_ok=False)
        manifest = {
            "id": self.id,
            "role": self.role,
            "contract": HARNESS_V2,
            "backend": self.config.backend,
            "harness": self.config.harness,
            "model": self.config.model,
            "environment": self.config.environment,
            "task": self.config.task,
            "revision_limits": self.config.revision_limits if self.role == "scoring" else [0],
            "config_digest": fingerprint(self.config.to_dict()),
            "binding_digest": self.binding,
            "prepared_digest": prepared["digest"] if prepared else None,
            "cases": cases,
        }
        if manifest["revision_limits"] is None:
            del manifest["revision_limits"]
        write_new_json(self.root / "experiment.json", manifest)
        self.emit("experiment.started", manifest)

    def emit(self, kind, data):
        self.seq += 1
        event = {"seq": self.seq, "type": kind, "data": json_value(data)}
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(compact_json(event) + "\n")

    def finish(self, result):
        data = json_value(result)
        data.setdefault("id", self.id)
        data.setdefault("contract", HARNESS_V2)
        data.setdefault("status", "completed")
        if data["id"] != self.id or data["contract"] != HARNESS_V2:
            raise ValueError("Unexpected experiment identity or contract")
        data.update(
            output=str(self.root),
            backend=self.config.backend,
            role=self.role,
            task=self.config.task,
            binding_digest=self.binding,
        )
        data["digest"] = _digest(data)
        filename = "report.json" if self.role == "scoring" else "prepared.json"
        write_new_json(self.root / filename, data)
        self.emit("experiment.completed", {"id": self.id, "status": data["status"], "digest": data["digest"]})
        return data


def preflight(source, components, *, probe=False):
    from .portable import resolve

    raw, path = _load(source)
    if isinstance(raw, dict) and raw.get("contract") == HARNESS_V3:
        from ...app.config import local_settings
        from ...backends import cap

        machine, _ = local_settings(components._local)
        if cap.route(raw, machine) != "cap":
            raise ValueError("V3 preflight is available for backend=cap only")
        return cap.resolve(raw, local=components._local, registry=components, check=True, probe=probe).readiness()
    return resolve(raw, path, components, check=True, probe=probe).readiness()


def plan(source, *, local, registry, components=None):
    from .trial_evaluation import schedule

    raw, path = _load(source)
    if isinstance(raw, dict) and raw.get("contract") == "alpha.eval/v1":
        from .portable import resolve

        return resolve(raw, path, components).plan
    return schedule(raw, path, local, registry, components=components)[0]


def run(source, *, local, components, registry, output, prepare, role="task_debugging", prepared=None, **overrides):
    raw, path = _load(source)
    if isinstance(raw, dict) and raw.get("contract") == "alpha.eval/v1":
        from .portable import resolve

        host_run_id = overrides.pop("host_run_id", None)
        expected = overrides.pop("expected_config_digest", None)
        if prepare or prepared is not None or overrides.keys() - {"emit", "cancelled"}:
            raise ValueError("Set all task options in the portable configuration")
        run = resolve(raw, path, components, check=True, host_run_id=host_run_id)
        if expected is not None and run.plan["config_digest"] != expected:
            raise ValueError("Experiment changed since preflight")
        return run.execute(output, reserve=host_run_id is not None, **overrides)
    if isinstance(raw, dict) and raw.get("contract") == HARNESS_V3:
        from .trial_evaluation import evaluate

        if prepare or prepared is not None or overrides.keys() - {"emit", "cancelled", "expected_config_digest"}:
            raise ValueError("Set V3 task bindings, seeds and trial limits in the experiment config")
        return evaluate(raw, path, local, registry, components, output, **overrides)
    config, path = _inputs(raw, path, overrides)
    if prepare and role not in ("task_debugging", "development"):
        raise ValueError("Preparation role must be task_debugging or development")
    prior = _prepared(prepared, config)
    if prior and config.task is None and prior["role"] == "task_debugging":
        config = replace(config, task=prior.get("task"))
    files = RunFiles(output, config, role if prepare else "scoring")
    try:
        if config.backend == "studio":
            from .studio_evaluation import studio

            result = studio(config, files, prior, local)
        else:
            from .native_evaluation import native

            result = native(config, files, prior, local, path, components, registry)
        return files.finish(result)
    except Exception as error:
        if files.seq:
            files.emit("experiment.failed", {"id": files.id, "error_type": type(error).__name__})
        raise
