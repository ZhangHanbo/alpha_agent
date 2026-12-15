"""Native v2 bindings. A harness only receives the hosted episode and its public ports."""

from dataclasses import asdict
from functools import partial

from ...app.evaluation import EVALUATION_PARTITIONS, select_cases
from ...app.inference import api_client
from ...evaluation import run_development, run_experiment
from ...eval.catalog import canonical_env, composition_protocol
from ...evaluation.adapters import make_harness
from ...evaluation.native import NativeBackend, native_tools
from ...evaluation.preparation import bind_prepared, preparation_role
from ...evaluation.protocol import code
from .client import _config
from .extensions import _InjectedModel, _plain


def _native_config(config, path, local):
    if config.studio_url or config.init_mode or config.library_digest or isinstance(config.experience, str):
        raise ValueError("Studio bindings require backend='studio'. Native experience is a mapping")
    if config.experience is not None and not isinstance(config.experience, dict):
        raise ValueError("Native experience is a mapping")
    if config.partition not in EVALUATION_PARTITIONS:
        raise ValueError("Unknown AlphaGym partition")
    simulator = {"env_id": config.environment, "env_task": config.task}
    composition = composition_protocol(simulator) or str(config.task).startswith("composition/")
    franka = canonical_env(config.environment) == "dual_franka" and not composition
    if franka and config.task is None:
        simulator["env_task"] = "block_transfer"
    if config.env_options is not None or franka:
        simulator["env_options"] = (
            config.env_options if config.env_options is not None else {"control_mode": "cartesian"}
        )
    runtime = {k: v for k, v in config.to_dict().items() if k.startswith("max_")}
    default_tools = (
        {"profile": "perception", "include": ["native_step"]}
        if composition
        else ("matched-arm" if franka else "manipulation")
    )
    raw = {
        "backend": "alphagym",
        "runtime": runtime,
        "simulator": simulator,
        "recording": "turns",
        "harness": {"kind": config.harness, "settings": config.settings},
        "tools": config.tools if config.tools is not None else default_tools,
    }
    if config.cases is not None:
        raw["cases"] = config.cases
    return _config(raw, path, local)


def _cases(config, native):
    if config.partition == "final" and composition_protocol(native["simulator"]) and config.seeds:
        raise ValueError("The independent final evaluation requires the full composition population")
    rows = select_cases(native, config.partition, selected=config.case_ids or ())
    if config.seeds:
        by_seed = {seed: [r for r in rows if r.get("seed") == seed] for seed in config.seeds}
        if any(len(group) != 1 for group in by_seed.values()):
            raise ValueError("Each native seed must select exactly one case. Use case_ids for ambiguous seeds")
        rows = [group[0] for group in by_seed.values()]
    task = native["simulator"].get("env_task")
    return [{**row, "environment": config.environment, "task": task or row.get("task")} for row in rows]


def _harness(name, registry, role, prepared):
    if name == "sym-ex":
        raise ValueError("Sym-Ex requires an approved Studio artifact")
    factory = registry.factory(name) if name in registry else partial(make_harness, name)
    instance = factory()
    spec = instance.describe()
    if role != "scoring":
        preparation_role(name, role)
        if not spec.supports_development:
            raise ValueError(f"{name} does not support preparation")
    elif not prepared and getattr(instance, "requires_artifact", False):
        raise ValueError(f"{name} requires a frozen preparation")
    return factory, spec


def _model(profile, components, local):
    if not profile:
        raise ValueError("Select a local model profile or register a trusted ModelPort with Rigo.registry")
    if profile in components._models:
        model = components._models[profile]
        return partial(_InjectedModel, model, _plain(model.identity))
    return partial(api_client, profile, local)


def native(config, files, prepared, local, path, components, registry):
    factory, spec = _harness(config.harness, registry, files.role, prepared)
    if files.role != "scoring" and config.partition != "development":
        raise ValueError("Preparation only accepts the development partition")
    native = _native_config(config, path, local)
    cases = _cases(config, native)
    if prepared:
        bind_prepared(prepared, spec, cases)
    model = _model(config.model, components, local)
    identity = model().identity
    tools = native_tools(native)
    simulator = native["simulator"]
    binding = {
        "harness": asdict(spec),
        "model": identity,
        "model_profile": config.model,
        "tools": tools.digest,
        "environment": config.environment,
        "env_options": simulator.get("env_options"),
        "source": simulator.get("source_distribution", simulator.get("source_commit")),
        "experience": config.experience or {},
    }
    files.begin(binding, cases, prepared)
    options = {**config.to_dict(), "id": files.id, "episode_role": files.role, "cases": cases, "tools": native["tools"]}
    kwargs = dict(
        backend_factory=lambda case: NativeBackend(native, tools, files.root / "trials"),
        harness_factory=factory,
        model_factory=model,
        tools=tools,
        experience=config.experience,
        emit=files.emit,
    )
    if files.role != "scoring":
        result = run_development(options, **kwargs)
        code(result["artifact"])
        return result
    return run_experiment(options, prepared=prepared, **kwargs)
