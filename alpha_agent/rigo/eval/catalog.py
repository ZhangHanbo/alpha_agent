"""Select ordered campaign cases while preserving the native reset payload."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

from ..contracts.open_task import OPEN_TABLETOP_TASK, is_open_tabletop, require_benchmark
from ..core.errors import ConfigError
from .benchmarks import cases_for
from .faults import fault_cases_for


RUNTIME_OPTIONS = frozenset(
    {
        "endpoint",
        "instance_endpoints",
        "endpoint_wait_s",
        "timeout",
        "reset_timeout",
        "source_root",
        "config_root",
        "robosuite_root",
    }
)
TEST_SPLITS = ("test_id", "test_composition", "test_paraphrase", "test_semantic", "test_visual")
EVALUATION_PARTITIONS = ("train", "development", "final", "validation", *TEST_SPLITS, "pretrain", "target")
COMPOSE_PROTOCOL = "franka_dual_pnp_compose/v1"
ENV_ALIASES = {
    "playground.franka": "dual_franka",
    "playground.flexiv": "dual_flexiv",
    "playground.autolife": "autolife",
    "benchmark.libero": "libero_classic",
    "benchmark.libero_pro": "libero_pro",
    "benchmark.robocasa365": "robocasa365",
    "benchmark.behavior_1k": "behavior_1k",
}
RELAY_TASKS = frozenset({"relay", "object_centric.franka_dual_pnp_v1", "object_centric.causal_dual_franka_v1"})
COMPOSITION_TASKS = frozenset({"composition", "franka_dual_pnp_compose", "causal_pybullet_dual_franka_composition_v1"})
T08_TASKS = frozenset({"t08", "long_horizon.flexiv_rearrange_v1", "long_horizon.causal_dual_flexiv_t08_v1"})
_NATIVE_SPLITS = {"robocasa": {"pretrain", "target"}, "behavior": {"public_test", "train"}}
_NATIVE_TRAINING = {"robocasa": "pretrain", "behavior": "train"}
_ENV_BACKENDS = {"robocasa365": "robocasa", "behavior_1k": "behavior"}


def canonical_env(env_id):
    """Read existing portable configurations while emitting canonical IDs."""
    return ENV_ALIASES.get(env_id, env_id) if isinstance(env_id, str) else env_id


def composition_protocol(simulator):
    return canonical_env(simulator.get("env_id")) == "dual_franka" and simulator.get("env_task") in {
        "composition",
        COMPOSE_PROTOCOL,
    }


def validate_backend_options(config):
    """Reject ambiguous simulator selectors before selecting cases or opening a worker."""
    simulator = config.get("simulator", {})
    env_id, task = simulator.get("env_id"), simulator.get("task")
    if env_id is not None:
        if not isinstance(env_id, str) or not env_id.strip() or config["backend"] != "alphagym":
            raise ConfigError("simulator.env_id requires the AlphaGym backend and a nonempty environment ID")
        if task is not None:
            raise ConfigError("Choose simulator.task or simulator.env_id with simulator.env_task")
    elif simulator.get("env_task") is not None or simulator.get("env_options"):
        raise ConfigError("simulator.env_task and simulator.env_options require simulator.env_id")
    if task is not None and config["backend"] == "alphagym":
        if task not in RELAY_TASKS | COMPOSITION_TASKS | T08_TASKS | {OPEN_TABLETOP_TASK}:
            raise ConfigError(f"Unknown Rigo AlphaGym task {task!r}")


def supports_oracle(config):
    """The legacy Relay and scored Runtime V2 tasks expose the typed oracle."""
    validate_backend_options(config)
    return config["backend"] == "alphagym" and not (
        is_open_tabletop(config) or config.get("simulator", {}).get("env_id")
    )


def case_partition(case):
    """Legacy cases without a split are development cases only."""
    return case.get("partition", case.get("split", "development"))


def _generated_franka(simulator):
    return canonical_env(simulator.get("env_id")) == "dual_franka" and simulator.get("env_task") == "block_transfer"


def available_partitions(config):
    """List campaign partitions without starting a worker or reading a native catalog."""
    validate_backend_options(config)
    if is_open_tabletop(config):
        return []
    if isinstance(cases := config.get("cases"), list):
        return list(dict.fromkeys(case_partition(case) for case in cases))
    simulator = config.get("simulator", {})
    task = simulator.get("task")
    if composition_protocol(simulator):
        return ["development", "final"]
    if simulator.get("env_id") and not _generated_franka(simulator):
        raise ConfigError("AlphaGym environment configurations must declare their ordered cases")
    if config["backend"] == "libero" or task in T08_TASKS:
        return ["development"]
    if task in COMPOSITION_TASKS:
        return ["development", "train", "validation", *TEST_SPLITS]
    if config["backend"] == "robocasa":
        return ["development", "pretrain", "target", "final"]
    if config["backend"] == "behavior":
        return ["development", "final"]
    return ["development", "train", "final"]


def native_backend(config):
    return _ENV_BACKENDS.get(canonical_env(config.get("simulator", {}).get("env_id")), config["backend"])


def native_training_split(config):
    return _NATIVE_TRAINING.get(native_backend(config))


def _catalog_rows(simulator, script, *args):
    """Use the configured worker's interpreter and environment, without caching mutable checkouts."""
    runtime = str(Path(simulator.get("runtime_python", sys.executable)).expanduser().absolute())
    process_env = dict(os.environ)
    if simulator.get("source_root") or simulator.get("source_distribution"):
        roots = [str(Path(__file__).resolve().parents[3])]
        if root := simulator.get("source_root"):
            roots.append(str(Path(root).expanduser().resolve()))
        process_env["PYTHONPATH"] = os.pathsep.join(roots)
    process_env.update(simulator.get("env", {}))
    try:
        result = subprocess.run(
            [runtime, "-c", script, *args], env=process_env, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Cannot start the configured AlphaGym catalog interpreter") from exc
    if result.returncode or not result.stdout.strip():
        raise ValueError(f"Cannot resolve the AlphaGym catalog: {result.stderr.strip()[-500:]}")
    return json.loads(result.stdout.splitlines()[-1])


def composition_catalog(runtime_python, source_root, split=None, *, worker_env=None):
    # Catalog discovery runs in the configured simulator Python. No physics or model imports.
    source = """
import json
import sys
import alpha_gym as gym

protocol, split = sys.argv[1:3]
if split:
    rows = []
    if hasattr(gym, "iter_cases"):
        cases = gym.iter_cases(protocol, split=split)
    else:
        cases = (gym.resolve_case(protocol, task=task, instance=i, split=split)
                 for task in gym.list_tasks(protocol, split=split)
                 for i in gym.list_instances(protocol, task=task, split=split))
    for case in cases:
        rows.append(dict(id=f"{protocol}/{split}/{case.task_id}/{case.instance}", task_id=case.task_id,
                         seed=case.seed, instance=case.instance, split=case.split, suite="alphagym",
                         protocol_id=case.protocol_id, manifest_sha256=case.manifest_sha256))
else:
    from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_episode_plans
    rows = [dict(id=p.task_id, task_id=p.task_id, split=p.split, seed=p.scene_seed,
                 replica_index=p.replica_index, suite="alphagym")
            for p in build_episode_plans(train_replicas=1, eval_replicas=1)]
print(json.dumps(rows))
"""
    simulator = {"runtime_python": runtime_python, "source_root": source_root, "env": worker_env or {}}
    return tuple(_catalog_rows(simulator, source, COMPOSE_PROTOCOL, split or ""))


def _generated(config, partition, smoke, selected):
    backend = config["backend"]
    simulator = config.get("simulator", {})
    task = simulator.get("task")
    if composition_protocol(simulator):
        split = {"development": "dev", "final": "eval"}.get(partition)
        if not split or config.get("fault_matrix"):
            raise ValueError("Native composition requires development or final without fault injection")
        cases = composition_catalog(
            simulator.get("runtime_python", sys.executable),
            simulator.get("source_root"),
            split,
            **({"worker_env": simulator["env"]} if simulator.get("env") else {}),
        )
        return [
            {**row, "native_split": split, "partition": partition}
            for row in (cases[:1] if smoke and not selected else cases)
        ]
    if simulator.get("env_id"):
        if _generated_franka(simulator):
            return [
                {**case, "partition": partition}
                for case in cases_for("alphagym", partition, smoke=smoke)
                if case.get("condition") == "nominal"
            ]
        raise ValueError("AlphaGym environment configurations must declare their ordered cases")
    if backend == "libero":
        return [
            {
                "id": "spatial-0-init-0",
                "suite": "libero_spatial",
                "split": "development",
                "task_id": 0,
                "initial_state_index": 0,
                "seed": 0,
            }
        ]
    if backend == "alphagym" and task in COMPOSITION_TASKS:
        catalog = composition_catalog(simulator.get("runtime_python", sys.executable), simulator.get("source_root"))
        native_splits = {"validation" if partition == "development" else partition}
        cases = [
            {**case, "split": partition, "native_split": case["split"]}
            for case in catalog
            if case["split"] in native_splits
        ]
        if smoke and not selected:
            cases = cases[:1]
        return fault_cases_for(partition, cases=cases) if config.get("fault_matrix") else cases
    if backend == "alphagym" and task in T08_TASKS:
        return [
            {
                "id": f"t08-{seed}",
                "suite": "alphagym",
                "split": "development",
                "seed": seed,
                "task_id": "long_horizon.flexiv_rearrange_v1",
            }
            for seed in ((0,) if smoke else (0, 1))
        ]
    if backend == "alphagym" and config.get("fault_matrix"):
        return fault_cases_for(partition, smoke=smoke)
    return [{**case, "partition": partition} for case in cases_for(backend, partition, smoke=smoke)]


def _partition_cases(config, cases, partition):
    if not isinstance(cases, list) or any(
        not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"] for case in cases
    ):
        raise ValueError("Rigo cases must have explicit nonempty IDs")
    in_partition = []
    native_splits = _NATIVE_SPLITS.get(native_backend(config))
    for case in cases:
        if case_partition(case) != partition:
            continue
        resolved = {**deepcopy(case), "partition": partition}
        if native_splits:
            native = resolved.get("native_split", resolved.get("split"))
            previous = resolved.get("split")
            if native not in native_splits or (previous in native_splits and previous != native):
                raise ValueError(f"Rigo case {case['id']} must identify one valid native split")
            if partition == "train" and native != native_training_split(config):
                raise ValueError("The training partition requires native training cases")
            resolved.update(split=native, native_split=native)
        in_partition.append(resolved)
    return in_partition


def select_cases(config, partition, smoke=False, selected=()):
    """Freeze case order by campaign partition without rewriting the simulator's split."""
    require_benchmark(config)
    validate_backend_options(config)
    if smoke and partition not in {"train", "development"}:
        raise ValueError("Smoke populations are restricted to development or train")
    simulator = config.get("simulator", {})
    if partition == "final" and simulator.get("task") in COMPOSITION_TASKS:
        raise ValueError(
            "Historical composition is development-only. Use dual_franka with env_task=composition for final"
        )
    if composition_protocol(simulator) and partition == "final" and selected:
        raise ValueError("The independent final evaluation requires the full composition population")
    explicit = "cases" in config
    if (
        composition_protocol(simulator)
        and explicit
        and (partition == "final" or simulator.get("env_task") == COMPOSE_PROTOCOL)
    ):
        raise ValueError("The composition protocol requires the catalog population, not custom cases")
    cases = config["cases"] if explicit else _generated(config, partition, smoke, selected)
    in_partition = _partition_cases(config, cases, partition)
    by_id = {case["id"]: case for case in in_partition}
    if len(by_id) != len(in_partition) or len(set(selected)) != len(selected) or set(selected) - by_id.keys():
        raise ValueError("Rigo cases must be unique and selected from the requested split")
    if selected:
        in_partition = [case for case in in_partition if case["id"] in selected]
    elif explicit and smoke:
        in_partition = in_partition[:1]
    if not in_partition:
        raise ValueError("No Rigo cases match the requested selection")
    return in_partition


def research_cases(simulator, partition):
    """Ask the pinned Gym Python for its public Case v2 population, without opening a world."""
    env, task = simulator["env_id"], simulator["env_task"]
    request = {k: v for k, v in simulator.get("env_options", {}).items() if k not in RUNTIME_OPTIONS}
    if request.keys() & {"name", "task", "scope", "task_options"}:
        raise ValueError("Select a single research task using the environment fields")
    backend = _ENV_BACKENDS.get(canonical_env(env))
    if backend:
        split = _NATIVE_TRAINING[backend] if partition == "train" else partition
        if split in _NATIVE_SPLITS[backend] and request.setdefault("split", split) != split:
            raise ValueError("Research partition conflicts with the native split")
    source = """
import alpha_gym as gym, json, sys
name, task, arguments = sys.argv[1:]
options = json.loads(arguments)
scope = "selected" if options.keys() & {"instance", "instance_id", "replica_index"} else "all"
population = gym.iter_cases(name, task=task, scope=scope, **options)
print(json.dumps([case.record() for case in population]))
"""
    rows = []
    for case in _catalog_rows(simulator, source, env, task, json.dumps(request)):
        instance = case["instance"] if case["instance"] is not None else case["seed"]
        key = f"{env}/{task}/{case['split'] or partition}/{instance}"
        item = {**case, "id": key, "partition": partition, "suite": "alphagym", "native_split": case["split"]}
        if case["instance"] is None:
            item.pop("instance")
        rows.append(item)
    return rows
