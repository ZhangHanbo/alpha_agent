"""Select ordered campaign cases while preserving the native reset payload."""

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

from ..contracts.open_task import OPEN_TABLETOP_TASK, is_open_tabletop, require_benchmark
from ..core.errors import ConfigError
from .benchmarks import cases_for
from .faults import fault_cases_for


TEST_SPLITS = ("test_id", "test_composition", "test_paraphrase", "test_semantic", "test_visual")
EVALUATION_PARTITIONS = ("train", "development", "final", "validation", *TEST_SPLITS, "pretrain", "target")
RELAY_TASKS = frozenset({"relay", "object_centric.causal_dual_franka_v1"})
COMPOSITION_TASKS = frozenset({"composition", "causal_pybullet_dual_franka_composition_v1"})
T08_TASKS = frozenset({"t08", "long_horizon.causal_dual_flexiv_t08_v1"})
_NATIVE_SPLITS = {"robocasa": {"pretrain", "target"}, "behavior": {"public_test", "train"}}
_NATIVE_TRAINING = {"robocasa": "pretrain", "behavior": "train"}
_ENV_BACKENDS = {"benchmark.robocasa365": "robocasa", "benchmark.behavior_1k": "behavior"}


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
    return simulator.get("env_id") == "playground.franka" and simulator.get("env_task") == "block_transfer"


def available_partitions(config):
    """List campaign partitions without starting a worker or reading a native catalog."""
    validate_backend_options(config)
    if is_open_tabletop(config):
        return []
    if isinstance(cases := config.get("cases"), list):
        return list(dict.fromkeys(case_partition(case) for case in cases))
    simulator = config.get("simulator", {})
    task = simulator.get("task")
    if simulator.get("env_id") and not _generated_franka(simulator):
        raise ConfigError("AlphaGym environment configurations must declare their ordered cases")
    if config["backend"] == "libero" or task in T08_TASKS:
        return ["development"]
    if task in COMPOSITION_TASKS:
        return ["development", "train", "final", "validation", *TEST_SPLITS]
    if config["backend"] == "robocasa":
        return ["development", "pretrain", "target", "final"]
    if config["backend"] == "behavior":
        return ["development", "final"]
    return ["development", "train", "final"]


def native_backend(config):
    return _ENV_BACKENDS.get(config.get("simulator", {}).get("env_id"), config["backend"])


def native_training_split(config):
    return _NATIVE_TRAINING.get(native_backend(config))


@lru_cache(maxsize=16)
def composition_catalog(runtime_python, source_root):
    source = """
import json
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import build_episode_plans
print(json.dumps([{"id": plan.task_id, "task_id": plan.task_id, "split": plan.split,
                   "seed": plan.scene_seed, "replica_index": plan.replica_index, "suite": "alphagym"}
                  for plan in build_episode_plans(train_replicas=1, eval_replicas=1)]))
"""
    environment = {**os.environ}
    if source_root:
        environment["PYTHONPATH"] = str(Path(source_root).expanduser().absolute())
    result = subprocess.run(
        [str(Path(runtime_python).expanduser().absolute()), "-c", source],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Cannot read the frozen AlphaGym composition catalog: {result.stderr.strip()}")
    return tuple(json.loads(result.stdout.splitlines()[-1]))


def _generated(config, partition, smoke, selected):
    backend = config["backend"]
    simulator = config.get("simulator", {})
    task = simulator.get("task")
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
        native_splits = (
            {"validation"}
            if partition == "development"
            else (set(TEST_SPLITS) if partition == "final" else {partition})
        )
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
                "task_id": "long_horizon.causal_dual_flexiv_t08_v1",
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
    explicit = "cases" in config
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
