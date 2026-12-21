"""Bind the shared Task scheduler to AlphaGym, standalone CAP or Studio."""

from dataclasses import replace
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from alpha_agent_sdk import ExperimentConfig, HARNESS_V3, StudioClient
from alpha_agent_sdk.client import StudioError

from ...app.config import local_settings
from ...backends import cap
from ...core.digest import fingerprint
from ...core.jsonio import compact_json, json_value, read_json, write_new_json
from ...eval import catalog
from ...evaluation.v3.config import plan_experiment
from ...evaluation.v3.registry import factories, isolated_factories
from . import native_evaluation as native
from .client import _output


def _native_case_pool(config, environment, task, role):
    ids = task.get(f"{role}_case_ids")
    seeds = task.get(f"{role}_seeds")
    if ids == [] or seeds == []:
        return []
    # Repeated debug initializations are valid. The benchmark reader requires unique selections.
    selected = list(dict.fromkeys(ids)) if ids else None
    rows = native._cases(replace(config, case_ids=selected, seeds=seeds), environment)
    if ids:
        by_id = {row["id"]: row for row in rows}
        return [by_id[key] for key in ids]
    return rows


def _layout_key(case):
    # AlphaGym relay directions share the same physical reset for one seed.
    if case.get("direction") and case.get("seed") is not None and case.get("task") == "block_transfer":
        return "relay", case["seed"]
    return "case", case["id"]


def _distinct(rows, excluded=()):
    seen = {_layout_key(row) for row in excluded}
    for row in rows:
        key = _layout_key(row)
        if key not in seen:
            yield row
            seen.add(key)


def _layouts(config, environment, task, budget, n):
    tests = _native_case_pool(config, environment, task, "test")
    simulator = environment["simulator"]
    # Keep the entire final population for both task-based and environment-based catalogs.
    composition = simulator.get("task") in catalog.COMPOSITION_TASKS
    if hasattr(catalog, "composition_protocol"):
        composition |= catalog.composition_protocol(simulator)
    else:
        composition |= simulator.get("env_task") in catalog.COMPOSITION_TASKS
    final = config.partition == "final" and composition
    selected = final or "test_seeds" in task or "test_case_ids" in task
    debugging = "debug_seeds" in task or "debug_case_ids" in task
    candidates = []
    if budget or debugging:
        candidates = _native_case_pool(replace(config, partition="development"), environment, task, "debug")
    if not selected:
        tests = list(_distinct(tests, candidates if debugging else ()))[:n]
    if len(tests) != n:
        raise ValueError(f"num_test_trials must match the selected population ({len(tests)})")
    debug = candidates if debugging else list(_distinct(candidates, tests))[:budget]
    if len(list(_distinct(tests, debug))) != n:
        raise ValueError("Use distinct test layouts disjoint from debug layouts")
    return {"debug_cases": debug, "test_cases": tests, "partition": config.partition}


def _snapshot(raw, machine):
    name = raw.get("experience")
    entries = {} if name in (None, "empty") else machine.get("v3_experience", {}).get(name)
    if not isinstance(entries, dict):
        raise ValueError("Select an installed native experience snapshot")
    digest = fingerprint(entries)
    if raw.get("library_digest", digest) != digest:
        raise ValueError("Experience snapshot digest mismatch")
    return entries, digest


def _frozen(task, spec, machine, base):
    name = task.get("artifact")
    if not name:
        return None, []
    path = machine.get("v3_artifacts", {}).get(name)
    if not isinstance(path, str):
        raise ValueError("Select a named frozen native artifact in rigo.local.json")
    body = read_json(base / Path(path).expanduser())
    digest = body.pop("digest", None)
    if fingerprint(body) != digest:
        raise ValueError("Frozen artifact digest mismatch")
    for key in ("environment", "task"):
        if body.get(key) != task[key]:
            raise ValueError("Frozen artifact task mismatch")
    if body.get("harness") != spec.name or body.get("version") != spec.version:
        raise ValueError("Frozen artifact method mismatch")
    if not isinstance(body.get("artifact"), dict):
        raise ValueError("Missing executable in frozen artifact")
    return body["artifact"], body.get("history")


def installed(local, registry):
    """Return the native host's authorized V3 registrations."""
    methods = factories(registry)
    plugins = isolated_factories(local=local)
    if plugins.keys() & methods.keys():
        raise ValueError("An enabled plugin shadows an installed V3 method")
    return {**methods, **plugins}


def _pin_experience(request, plan):
    for key in ("experience", "library_digest"):
        if plan.get(key):
            request.setdefault(key, plan[key])


class NativeBindings(NamedTuple):
    """Resolved AlphaGym methods and environments. No simulator is opened by planning."""

    tasks: dict
    factory: object
    experience: dict

    def single_environment(self):
        ((environment, _, _),) = self.tasks.values()
        return environment


def schedule(raw, path, local, registry, *, components=None, submitting=False, explicit=None, methods=None):
    if not isinstance(raw, dict) or raw.get("contract") != HARNESS_V3:
        raise ValueError(f"Expected a {HARNESS_V3} experiment")
    machine, location = local_settings(local)
    backend = cap.route(raw, machine)
    if backend == "cap":
        bound = cap.resolve(raw, local=local, registry=components, check=submitting)
        return bound.plan, bound
    if backend == "studio":
        url = raw.pop("studio_url", None) or machine.get("studio_url", "http://127.0.0.1:8766")
        client = StudioClient(url, version="v3")
        if submitting and raw.get("id") and not raw.get("library_digest"):
            # An identical retry must reuse the first submission's pin even if the library head moved.
            try:
                prior = client.experiment(raw["id"]).status()
            except StudioError as error:
                if error.status != 404:
                    raise
            else:
                _pin_experience(raw, prior["config"])
        raw.setdefault("id", uuid4().hex)
        return client.plan(raw), client
    methods = methods or installed(local, registry)
    cache = {}
    entries, digest = _snapshot(raw, machine)
    raw["library_digest"] = digest

    def resolve(task, spec, budget, n):
        if "init_mode" in task:
            raise ValueError("Native layouts use benchmark case IDs or seeds")
        if "artifact" in task and not getattr(methods[spec.name](), "accepts_artifact", True):
            raise ValueError(f"{spec.name} expects online decisions")
        config = ExperimentConfig(
            harness=spec.name,
            tools={} if explicit else raw.get("tools"),
            environment=task["environment"],
            task=task["task"],
            partition=task.get("partition", "development"),
            cases=task.get("cases"),
            env_options=task.get("env_options"),
            **{k: v for k, v in raw.get("limits", {}).items() if k in {"max_wall_s", "max_controls", "max_calls"}},
        )
        environment = native._native_config(config, path, local)
        if explicit:
            explicit(environment, task, machine)
        fps = environment["simulator"].pop("recording_fps", None)
        environment["recording"] = {"level": "video", "fps": fps} if fps is not None else "video"
        environment["evaluation_contract"] = HARNESS_V3
        artifact, history = _frozen(task, spec, machine, location.parent if location else Path.cwd())
        cache[(task["environment"], task["task"])] = (environment, artifact, history)
        layouts = _layouts(config, environment, task, budget if not artifact and spec.supports_debugging else 0, n)
        prior = [row["initialization"] for row in history or () if row.get("initialization", {}).get("id")]
        seen = {t.get("case_id") for t in history or ()}
        tests = layouts["test_cases"]
        if len(list(_distinct(tests, prior))) != n or any(case.get("id") in seen for case in tests):
            raise ValueError("Frozen policy used a test layout during debugging")
        return {
            **layouts,
            "effective_tools": environment.get("explicit_toolset", environment["tools"]),
            "artifact_digest": fingerprint(artifact) if artifact else None,
        }

    plan = plan_experiment(raw, factories=methods, resolve_cases=resolve)
    method = methods[plan["harness"]["name"]]
    return plan, NativeBindings(cache, method, entries)


def _native(plan, context, root, components, local, emit, *, model_factory=None, selected=None, cancelled=None):
    from ...evaluation.v3.engine import run_experiment

    cache, method, experience = context
    spec = method().describe()
    if (
        spec.requires_model
        and (not spec.requires_artifact or plan["evaluation"]["max_debug_trials"])
        and not plan.get("model")
        and any(not row.get("artifact") for row in plan["tasks"])
    ):
        raise ValueError("Select a model profile before dispatching an online method")
    model = model_factory or (native._model(plan["model"], components, local) if plan.get("model") else lambda: None)

    def bindings(task):
        config, artifact, history = cache[(task["environment"], task["task"])]
        tools = selected[0] if selected else native.native_tools(config)
        if spec.required_tools and not selected:
            spec.require_tools(tool["name"] for tool in tools.specs)

        def save_artifact(artifact, evidence):
            body = {
                "environment": task["environment"],
                "task": task["task"],
                "artifact": artifact,
                "history": evidence,
                "harness": plan["harness"]["name"],
                "version": plan["harness"]["version"],
            }
            digest = fingerprint(body)
            path = root / "artifacts" / f"{digest}.json"
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                write_new_json(path, {**body, "digest": digest})
            return digest

        def backend_factory(case):
            backend = native.NativeBackend(config, tools, root / "trials")
            backend.public_tools = selected[1] if selected else tools
            return backend

        return dict(
            backend_factory=backend_factory,
            harness_factory=method,
            model_factory=model,
            tools=selected[1] if selected else tools,
            experience=experience,
            artifact=artifact,
            history=history,
            save_artifact=save_artifact,
        )

    return run_experiment(plan, bindings=bindings, emit=emit, cancelled=cancelled)


def reserve_request(plan, root, *, state):
    """Reserve an explicit request before dispatch or verify its completed result."""
    receipts = state / ".requests"
    receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = receipts / (fingerprint(plan["id"]) + ".json")
    if root.exists() and not path.exists():
        raise FileExistsError(root)
    try:
        write_new_json(path, {"id": plan["id"], "config_digest": plan["config_digest"], "root": str(root)})
        return None
    except FileExistsError:
        receipt = read_json(path)
    if receipt["config_digest"] != plan["config_digest"]:
        raise ValueError("An experiment with this ID has a different configuration")
    report = Path(receipt["root"]) / "report.json"
    if not report.exists():
        raise RuntimeError("This request is active or interrupted. Its reserved trials cannot be replayed")
    data = read_json(report)
    digest = fingerprint({k: v for k, v in data.items() if k not in {"output", "digest"}})
    if data["id"] != plan["id"] or data.get("config_digest") != plan["config_digest"] or data.get("digest") != digest:
        raise ValueError("Persisted experiment identity or digest mismatch")
    if "files" in data:
        from ...evaluation.evidence import verify

        return verify(report.parent)
    return data


def evaluate(raw, path, local, registry, components, output, *, emit=None, cancelled=None, expected_config_digest=None):
    from ...evaluation.evidence import inventory

    plan, context = schedule(raw, path, local, registry, components=components, submitting=True)
    if expected_config_digest is not None and plan["config_digest"] != expected_config_digest:
        raise ValueError("Experiment changed since preflight")
    if cancelled is not None and isinstance(context, StudioClient):
        raise ValueError("For Studio cancellation use the StudioClient experiment handle")
    root = Path(output if output is not None else Path("outputs/evaluation") / plan["id"]).expanduser().absolute()
    if not isinstance(context, StudioClient) and "id" in raw:
        state = Path("outputs/evaluation") if isinstance(context, NativeBindings) else context.request_state
        if state is None:
            raise ValueError("CAP deployment must provide a request state directory")
        previous = reserve_request(plan, root, state=state)
        if previous is not None:
            return previous
    root = _output(root)
    root.mkdir(parents=True, exist_ok=False)
    write_new_json(root / "experiment.json", plan)
    seq = 0
    (root / "events.jsonl").touch(exist_ok=False)

    def record_event(kind, data):
        nonlocal seq
        seq += 1
        row = {"seq": seq, "type": kind, "data": json_value(data)}
        with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(compact_json(row) + "\n")
        if emit:
            emit(kind, row["data"])

    try:
        if isinstance(context, StudioClient):
            _pin_experience(raw, plan)
            job = context.evaluate(raw)
            for event in job.events():
                record_event(event["type"], event["data"])
            report = job.wait()
        elif isinstance(context, NativeBindings):
            report = _native(plan, context, root, components, local, record_event, cancelled=cancelled)
        else:
            if context.run is None:
                raise ValueError("CAP runtime is not ready for dispatch")
            report = context.run(root, record_event, cancelled)
        if report["id"] != plan["id"]:
            raise ValueError("Experiment identity changed during dispatch")
        data = json_value({**report, "contract": HARNESS_V3, "backend": plan["backend"], "output": str(root)})
        data["files"] = inventory(root)
        data["digest"] = fingerprint({key: value for key, value in data.items() if key != "output"})
        write_new_json(root / "report.json", data)
        return data
    except BaseException as exc:
        record_event("experiment.failed", {"id": plan["id"], "error_type": type(exc).__name__})
        raise
