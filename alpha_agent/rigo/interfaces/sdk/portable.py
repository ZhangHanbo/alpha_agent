"""Single alpha.eval/v1 front door. Scheduling and scoring stay with their original owners."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from importlib.util import find_spec
from inspect import getsourcefile, signature
from uuid import UUID, uuid4

from alpha_agent_sdk import ExperimentConfigV3, HARNESS_V3, ModelCompletion, ModelReadiness
from ...app.config import local_settings
from ...app.readiness import check_worker
from ...backends import cap
from ...core.digest import fingerprint, file_sha256
from ...core.jsonio import json_value
from ...evaluation.selection import SelectedTools, describe, primitives
from ...evaluation.v3.config import resolve_method
from . import trial_evaluation as trials
from .client import _output

CONTRACT = "alpha.eval/v1"


def _object(data, required, optional=()):
    if not isinstance(data, dict) or set(required) - data.keys():
        raise ValueError(f"Expected object with fields {sorted(required)}")
    if unknown := data.keys() - set(required) - set(optional):
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return data


def _name(value):
    return isinstance(value, str) and value and value.strip() == value


def parse(config):
    from ...eval.catalog import RUNTIME_OPTIONS
    from ...evaluation.evidence import clean

    _object(config, {"contract", "agent", "environment", "evaluation"})
    if clean(config) != config:
        raise ValueError("Keep credentials and endpoints in the local deployment configuration")
    if config["contract"] != CONTRACT:
        raise ValueError(f"Expected {CONTRACT}")
    agent = _object(config["agent"], {"harness", "model", "toolset"}, {"settings", "experience", "artifact"})
    names = agent["toolset"]
    if not isinstance(names, list) or not all(map(_name, names)) or len(set(names)) != len(names):
        raise ValueError("agent.toolset must be an ordered list of unique tool names")
    if not _name(agent["harness"]) or (agent["model"] is not None and not _name(agent["model"])):
        raise ValueError("Select a named harness and model or null")
    ev = config["evaluation"]
    if not isinstance(ev, dict) or ev.get("mode") not in {"benchmark", "research"}:
        raise ValueError("Select evaluation.mode research or benchmark")
    env = config["environment"]
    if not isinstance(env, dict) or not _name(env.get("name")) or env["name"].startswith("real."):
        raise ValueError("Select a named simulation environment")
    opts = env.get("env_options", {})
    if not isinstance(opts, dict) or opts.keys() & RUNTIME_OPTIONS:
        raise ValueError("Put worker paths and endpoints in local evaluation_workers")
    result = {"contract": HARNESS_V3, "harness": {"name": agent["harness"], "settings": agent.get("settings", {})}}
    if agent["model"] is not None:
        result["model"] = agent["model"]
    if ev["mode"] == "benchmark":
        _object(ev, {"mode"})
        _object(env, {"name", "protocol"}, {"split", "suite", "perturbation", "task_set"})
        if {"experience", "artifact"} & agent.keys():
            raise ValueError("Frozen benchmark policies cannot load research artifacts")
        return result
    schema = ExperimentConfigV3.schema()["properties"]
    limits = schema["limits"]["properties"]
    options = set(schema["evaluation"]["properties"]) - {"num_test_trials"}
    _object(ev, {"mode"}, {*options, *limits, "trials"})
    _object(env, {"name", "task"}, set(schema["tasks"]["items"]["properties"]) - {"environment", "cases", "artifact"})
    result["limits"] = {k: ev[k] for k in limits if k in ev}
    result["evaluation"] = {k: ev[k] for k in options if k in ev}
    if "trials" in ev:
        result["evaluation"]["num_test_trials"] = ev["trials"]
    result["tasks"] = [{"environment": env["name"], **{k: v for k, v in env.items() if k != "name"}}]
    result.update({k: agent[k] for k in ("experience", "artifact") if k in agent})
    return deepcopy(result)


class BoundModel:
    """Identity and offered-tools checks on both sides of every inference."""

    def __init__(self, model, identity, names):
        self._model = model
        self.identity = identity
        self._returned = identity.get("returned_model")
        self._allowed = set(names) | {"finish", "observe", "recover"}
        self._verify()

    def _verify(self, result=None):
        for current in (self._model.identity, result.get("identity") if result is not None else None):
            if current is None:
                continue
            observed = json_value(current)
            if "returned_model" in self.identity and observed.get("returned_model"):
                self._returned = self._returned or observed["returned_model"]
                if self._returned != observed["returned_model"]:
                    raise ValueError("Model endpoint changed identity")
                observed["returned_model"] = self.identity["returned_model"]
            if observed != self.identity:
                raise ValueError("Model identity changed")

    def preflight(self):
        check = self._model.preflight()
        self._verify(check)
        if check is not None and check.get("ready") is not True:
            raise ValueError(check.get("reason") or "Model unavailable")
        return ModelReadiness(ready=True, identity=self.identity, reason=None)

    def complete(self, messages, *, tools=None, tool_choice=None):
        self._verify()
        if any(s.get("function", s).get("name") not in self._allowed for s in tools or ()):
            raise ValueError("Model was offered an unselected tool")
        if tool_choice is not None and not tools:
            raise ValueError("tool_choice requires tools")
        if (tools or tool_choice) and not self.identity.get("tool_calls"):
            raise ValueError("Model does not support tool calls")
        value = self._model.complete(messages, tools=tools, tool_choice=tool_choice)
        result = ModelCompletion.from_dict(value)
        self._verify(result)
        if not isinstance(result.get("text"), str) or not isinstance(result.get("tool_calls"), list):
            raise ValueError("Invalid ModelCompletion")
        return result


def model_factory(registry, agent, spec, probe=False):
    """Bind only registered model profiles. Validate capabilities before dispatch."""
    profile = agent["model"]
    if profile is None:
        if spec.requires_model and not (spec.requires_artifact and agent.get("artifact")):
            raise ValueError(f"{spec.name} requires a model")
        return lambda: None
    if profile not in registry.models():
        raise ValueError(f"Unknown model profile: {profile}")
    model = registry.model(profile)
    identity = json_value(model.identity)
    for required, key in ((spec.requires_images, "images"), (spec.requires_tool_calls, "tool_calls")):
        if required and identity.get(key) is not True:
            raise ValueError(f"{spec.name} requires model capability {key}")
    if probe:
        BoundModel(model, identity, agent["toolset"]).preflight()
    return lambda: BoundModel(registry.model(profile), deepcopy(identity), agent["toolset"])


def components(rigo, config, *, request=None, probe=False, native_tools=(), check=False, methods=None):
    request = request or parse(config)
    registry = getattr(rigo, "registry", rigo)
    if methods is None:
        methods = trials.installed(registry._local, registry.methods)
    agent, env = config["agent"], config["environment"]
    spec, _ = resolve_method(request["harness"], methods)
    names = agent["toolset"]
    plugins = registry.tool_plugins(names)
    known = set(registry.tool_names()) | set(native_tools)
    if unknown := set(names) - known:
        raise ValueError(f"Unknown tools {sorted(unknown)}. Available: {sorted(known)}")
    spec.require_tools(names)
    mode = config["evaluation"]["mode"]
    for name, tool in plugins.items():
        schema = describe(tool)
        if env["name"] not in schema.get("environments", [env["name"]]) or mode not in schema.get("modes", [mode]):
            raise ValueError(f"{name} is incompatible with {env['name']} / {mode}")
        if check and (preflight := getattr(tool, "preflight", None)):
            preflight()
    factory = methods[spec.name]
    if mode == "benchmark" and not (spec.supports_step and callable(getattr(factory(), "step_policy", None))):
        raise ValueError(f"{spec.name} needs a step_policy for benchmark mode")
    if validate := getattr(factory(), "validate_selection", None):
        validate(agent["model"], [describe(plugins[n]) if n in plugins else {"name": n} for n in names])
    return factory, model_factory(registry, agent, spec, probe), plugins


def _origin(instance):
    implementation = type(instance)
    try:
        source = getsourcefile(implementation)
    except TypeError:
        source = None
    return {
        "class": f"{implementation.__module__}.{implementation.__qualname__}",
        "sha256": file_sha256(source) if source and Path(source).is_file() else None,
    }


def _framework():
    """Bind the actual executing Python sources, including local unpublished changes."""
    import platform

    result = {"python": platform.python_version()}
    for name in ("alpha_agent", "alpha_agent_sdk", "cap_harness"):
        spec = find_spec(name)
        if spec and spec.origin:
            folder = Path(spec.origin).parent
            result[name] = fingerprint(
                {str(path.relative_to(folder)): file_sha256(path) for path in sorted(folder.rglob("*.py"))}
            )
    return result


def identities(harness_factory, model_factory, tools):
    model = model_factory()
    harness = harness_factory()
    model_id = getattr(model, "identity", None)
    if model_id:
        model_id = {**model_id, "fingerprint": fingerprint(model_id)}
    from ...evaluation.evidence import clean

    return clean(
        json_value(
            {
                "framework": _framework(),
                "harness": asdict(harness.describe()),
                "model": model_id,
                "origins": {
                    "harness": _origin(harness),
                    "model": _origin(model._model) if isinstance(model, BoundModel) else None,
                    "tools": {name: _origin(tool) for name, tool in getattr(tools, "_plugins", {}).items()},
                },
                "tools": list(tools.specs),
                "toolset": [s["name"] for s in tools.specs],
                "tool_digest": tools.digest,
            }
        )
    )


def _explicit(names, plugins, environment, task, machine):
    from ...eval.catalog import RUNTIME_OPTIONS, composition_protocol, research_cases

    from ...runtime.tools.definitions import AUTOLIFE_TOOLS

    capabilities = primitives(names, plugins)
    env = environment["simulator"]
    worker = dict(machine.get("evaluation_workers", {}).get(task["environment"], {}))
    deployment = worker.pop("env_options", {})
    if deployment.keys() - RUNTIME_OPTIONS:
        raise ValueError("Case options belong to environment.env_options, outside evaluation_workers")
    env.update(worker)
    if deployment:
        env["env_options"] = {**env.get("env_options", {}), **deployment}
    if env["env_id"] != task["environment"] or env["env_task"] != task["task"]:
        raise ValueError("Local deployment cannot override task or environment")
    environment["explicit_toolset"] = names
    profile = {"profile": "motion", "sets": [], "include": capabilities}
    if any(tool.name in capabilities for tool in AUTOLIFE_TOOLS):
        if env["env_id"] != "autolife" or env["env_task"] != "mobile_push" or "native_step" in capabilities:
            raise ValueError("AutoLife tools require mobile_push without a raw action bypass")
        env["autolife_tools"] = True
    if "vla_act" in capabilities:
        if env["env_id"] != "libero_classic" or "hive_pi" not in env:
            raise ValueError("Configure evaluation_workers.libero_classic.hive_pi with pinned metadata")
        from ...runtime.tools.providers.hive_wire import check_raw_metadata, loopback_endpoint

        check_raw_metadata(env["hive_pi"].get("expected_metadata", {}))
        loopback_endpoint(env["hive_pi"].get("endpoint", ""))
        profile["providers"] = {"vla": {"kind": "hive_pi"}}
        environment["runtime"].update(
            max_controls_per_call=5,
            safety={"workspace": {"frame": "world", "lower_m": [-0.75, -0.75, 0.78], "upper_m": [0.75, 0.75, 1.65]}},
        )
    if "segment" in capabilities and "sam3" in machine.get("evaluation_providers", {}):
        profile.setdefault("providers", {})["sam3"] = machine["evaluation_providers"]["sam3"]
    environment["tools"] = profile
    if not composition_protocol(env) and (env["env_id"], env["env_task"]) != ("dual_franka", "block_transfer"):
        environment["cases"] = research_cases(env, task.get("partition", "development"))


@dataclass
class Resolved:
    config: dict
    plan: dict
    identities: dict
    run: Callable | None
    # A deployment may reserve request IDs independently of caller and output paths.
    request_state: Path | None = None

    def readiness(self):
        return {"ready": True, "plan": self.plan, "components": self.identities}

    def execute(self, output, *, emit=None, cancelled=None, reserve=False):
        from ...evaluation.evidence import Recorder

        if not self.run:
            raise ValueError("Run preflight before dispatch")
        root = Path(output or Path("outputs/evaluation") / self.plan["id"]).expanduser().absolute()
        if reserve:
            previous = trials.reserve_request(self.plan, root, state=self.request_state or root.parent)
            if previous is not None:
                return previous
        root = _output(root)
        recorder = Recorder(root, self.config, self.plan, self.identities, emit)
        try:
            report = self.run(root, recorder.event, cancelled)
            return recorder.finish(report)
        except BaseException as exc:
            recorder.event("experiment.failed", {"error_type": type(exc).__name__})
            raise


def _formal(config, request, method, model, plugins, check):
    from ...evaluation import benchmark

    env = config["environment"]
    spec, binding = resolve_method(request["harness"], {config["agent"]["harness"]: method})
    if spec.supported_environments and not {"*", "alphagym", env["name"]}.intersection(spec.supported_environments):
        raise ValueError("Unsupported benchmark environment")
    names = config["agent"]["toolset"]
    if set(names) != plugins.keys() or any(not callable(getattr(t, "step_policy", None)) for t in plugins.values()):
        raise ValueError("Benchmark tools must implement step_policy")
    population = benchmark.plan(env)
    if check:
        benchmark.preflight(env)
    options = {"settings": deepcopy(binding["settings"])} if binding["settings"] else {}
    try:
        signature(method().step_policy).bind(None, (), **options)
    except (ValueError, TypeError) as exc:
        raise ValueError("step_policy must accept model, tools and any selected settings") from exc
    schemas = [describe(t) for t in plugins.values()]
    bound = model()
    ids = {
        "framework": _framework(),
        "harness": asdict(spec),
        "model": getattr(bound, "identity", None),
        "toolset": names,
        "tools": schemas,
        "tool_digest": fingerprint(schemas),
    }
    from ...evaluation.evidence import clean

    ids["origins"] = {
        "harness": _origin(method()),
        "model": _origin(bound._model) if isinstance(bound, BoundModel) else None,
        "tools": {k: _origin(t) for k, t in plugins.items()},
    }
    ids = clean(json_value(ids))
    plan = {
        **population,
        "id": request.get("id", uuid4().hex),
        "harness": binding,
        "backend": "alphagym",
        "config_digest": fingerprint([config, ids, population]),
        "components": ids,
    }

    def run(root, emit, cancelled):
        if cancelled and cancelled():
            return {"trials": [], "status": "cancelled"}
        policy = method().step_policy(model(), tuple(plugins.values()), **options)
        try:
            if getattr(policy, "identity", None):
                emit("policy.pinned", {"identity": policy.identity})
            return benchmark.run(
                env, policy, output=root / "native", name=spec.name, version=spec.version, cancelled=cancelled
            )
        finally:
            if close := getattr(policy, "close", None):
                close()

    return Resolved(config, plan, ids, run if check else None)


def resolve(config, path, registry, *, check=False, probe=False, host_run_id=None):
    request = parse(config)
    if host_run_id is not None:
        if not isinstance(host_run_id, str) or host_run_id not in (UUID(host_run_id).hex, str(UUID(host_run_id))):
            raise ValueError("Host run ID must be a UUID")
        request["id"] = host_run_id
    if config["evaluation"]["mode"] == "research":
        machine, _ = local_settings(registry._local)
        if cap.route(request, machine, portable=True) == "cap":
            return cap.resolve(
                request, registry=registry, local=registry._local, config=config, check=check, probe=probe
            )
    method, model, plugins = components(registry, config, request=request, check=check, probe=probe)
    if config["evaluation"]["mode"] == "benchmark":
        return _formal(config, request, method, model, plugins, check)
    request["backend"] = "native"
    names = config["agent"]["toolset"]
    plan, context = trials.schedule(
        request,
        path,
        registry._local,
        registry.methods,
        explicit=partial(_explicit, names, plugins),
        methods={request["harness"]["name"]: method},
    )
    if not isinstance(context, trials.NativeBindings):
        raise ValueError("Expected a native simulation worker")
    environment = context.single_environment()
    sim = environment["simulator"]
    if check:
        check_worker(environment)
        if (
            method().describe().requires_artifact
            and not plan["evaluation"]["max_debug_trials"]
            and not plan["tasks"][0].get("artifact")
        ):
            raise ValueError("Provide a frozen artifact or an authorized debug budget")
        task = plan["tasks"][0]
        verification = {**sim, "_preflight_cases": task["test_cases"] + task["debug_cases"]}
        base = trials.native.native_tools({**environment, "simulator": verification})
        selected = SelectedTools(names, base, plugins, factory=registry.tool)
        ids = identities(method, model, selected)
    else:
        from .registry import deployed_catalog

        builtins = {s["name"]: s for s in deployed_catalog(registry._local)}
        schemas = [describe(plugins[name]) if name in plugins else builtins[name] for name in names]
        ids = {
            "framework": _framework(),
            "harness": asdict(method().describe()),
            "model": getattr(model(), "identity", None),
            "tools": schemas,
            "toolset": names,
            "tool_digest": fingerprint(schemas),
        }
    ids["environment"] = {
        k: sim[k] for k in ("env_id", "source_commit", "source_distribution", "allow_dirty") if k in sim
    }
    if sim.get("source_root"):
        from ...core.provenance import git_state

        state = git_state(sim["source_root"])
        ids["environment"].update(dirty=state["dirty"], dirty_diff_sha256=state["dirty_diff_sha256"])
    if "hive_pi" in sim:
        ids["policy"] = sim["hive_pi"]["expected_metadata"]
    from ...evaluation.evidence import clean

    ids = clean(json_value(ids))
    plan["tools"] = names
    plan["components"] = ids
    plan["config_digest"] = fingerprint([plan["config_digest"], config, ids])

    def run(root, emit, cancelled):
        return trials._native(
            plan,
            context,
            root,
            registry,
            registry._local,
            emit,
            model_factory=model,
            selected=(base, selected),
            cancelled=cancelled,
        )

    return Resolved(config, plan, ids, run if check else None)
