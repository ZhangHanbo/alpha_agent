"""Freeze explicit training and evaluation cases for mobile households."""

from copy import deepcopy
from itertools import product
from pathlib import Path

from ...core.jsonio import read_json
from ...eval.benchmarks import BEHAVIOR_REVISION, ROBOCASA_REVISION
from ...eval.catalog import select_cases


TRAIN_TASKS = ("PlaceBeveragesTogether", "RestockBowls", "DivideBuffetTrays")
ROBOSUITE_REVISION = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
ROBOCASA_FINAL = ("GatherTableware", "RecycleBottlesByType", "ArrangeBreadBasket")
BEHAVIOR_FINAL = ("picking_up_trash", "picking_up_toys", "bringing_water")
QWEN_SOURCE = "Qwen/Qwen3.5-9B"
QWEN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TRAIN_SEEDS = range(100_000, 100_150)


def _case(backend, partition, native_split, task, seed, *, condition="nominal", instance=None):
    key = seed if instance is None else instance
    faults = (
        []
        if condition == "nominal"
        else [{"kind": "depth_holes", "trigger": {"observation": 3}, "params": {"radius_px": 48}}]
    )
    result = {
        "id": f"{backend}-{partition}-{task}-{key}-{condition}",
        "task_id": task,
        "partition": partition,
        "split": native_split,
        "seed": seed,
        "group": condition,
        "condition": condition,
        "faults": faults,
    }
    if instance is not None:
        result["instance"] = instance
    return result


def _training_cases():
    # Interleave task families so a bounded pilot includes all three.
    return [_case("robocasa", "train", "pretrain", task, seed) for seed, task in product(TRAIN_SEEDS, TRAIN_TASKS)]


def _robocasa_cases(partition, conditions):
    if partition == "development":
        return [
            _case("robocasa", partition, "pretrain", task, seed, condition=condition)
            for task, seed, condition in product(TRAIN_TASKS, range(50_000, 50_010), conditions)
        ]
    return [
        _case("robocasa", partition, "target", task, seed, condition=condition)
        for task, seed, condition in product(ROBOCASA_FINAL, range(200_000, 200_020), conditions)
    ]


def _behavior_cases(partition, conditions):
    split = "train" if partition == "development" else "public_test"
    instances = range(250, 252) if partition == "development" else range(20)
    return [
        _case("behavior", partition, split, task, 0, condition=condition, instance=instance)
        for task, instance, condition in product(BEHAVIOR_FINAL, instances, conditions)
    ]


def _recovery_cases(nominal_run):
    cases = {case["id"]: case for case in _training_cases()}
    plan = read_json(nominal_run / "evaluation-plan.json")["inputs"]
    branches = []
    for index, declared in enumerate(plan["ordered_cases"]):
        parent = cases.get(declared["id"])
        if parent is None or any(declared.get(key) != value for key, value in parent.items()):
            continue
        bundle = nominal_run / "episodes" / f"{index:05d}"
        result_file = bundle / "result.json"
        if not result_file.is_file() or not (bundle / "teacher-proof.json").is_file():
            continue
        result = read_json(result_file)
        if result.get("status") != "completed" or result.get("score", {}).get("success") is not True:
            continue
        branch = {
            **parent,
            "id": f"{parent['id']}-grasp-miss",
            "parent_case_id": parent["id"],
            "condition": "forced_miss",
            "group": "forced_miss",
            "faults": [{"kind": "grasp_miss", "trigger": {"tool": "grasp", "nth": 1}, "params": {}}],
        }
        branches.append(branch)
    if not branches:
        raise ValueError("No successful nominal households cases were available for recovery")
    return branches


def _simulator_config(backend):
    paths = {
        "runtime_python": f"${{{backend}_python}}",
        "source_root": f"${{{backend}_root}}",
        "mobile_household": True,
    }
    if backend == "robocasa":
        return {**paths, "source_commit": ROBOCASA_REVISION, "robosuite_commit": ROBOSUITE_REVISION, "depth": True}
    return {**paths, "source_commit": BEHAVIOR_REVISION}


def _policy(baseline, checkpoint):
    model = {
        "device": "cuda:0",
        "dtype": "bfloat16",
        "enable_thinking": True,
        "max_response_tokens": 512,
        "max_prompt_tokens": 8192,
        "max_pixels": 262144,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": "qwen3_5",
        "gradient_checkpointing": True,
        "attn_implementation": "sdpa",
    }
    if baseline == "qwen-9b":
        model.update(source=QWEN_SOURCE, revision=QWEN_REVISION)
        return {"kind": "model", "model": model}
    policy = {"kind": "model", "baseline": "mimo-9b", "model": model}
    if checkpoint is not None:
        policy["checkpoint"] = str(checkpoint.resolve())
    return policy


def _population(backend, partition, perturbations, recovery_from, include_nominal):
    if recovery_from is not None:
        recovery = _recovery_cases(recovery_from)
        return [*_training_cases(), *recovery] if include_nominal else recovery
    if partition == "train":
        return _training_cases()
    conditions = ("nominal", "depth_dropout") if perturbations else ("nominal",)
    choose = _robocasa_cases if backend == "robocasa" else _behavior_cases
    return choose(partition, conditions)


def household_config(
    backend: str,
    partition: str,
    *,
    base=None,
    perturbations: bool = False,
    baseline: str = "mimo-9b",
    checkpoint: Path | None = None,
    recovery_from: Path | None = None,
    include_nominal: bool = False,
):
    if backend not in {"robocasa", "behavior"} or partition not in {"train", "development", "final"}:
        raise ValueError("Select a household backend and train, development, or final partition")
    if partition == "train" and (backend != "robocasa" or perturbations):
        raise ValueError("Household training uses RoboCasa pretrain and a separate recovery config")
    if recovery_from is not None and partition != "train":
        raise ValueError("Recovery cases must be in the training partition")
    if include_nominal and recovery_from is None:
        raise ValueError("Combining nominal and recovery cases requires a verified nominal run")
    if baseline not in {"mimo-9b", "qwen-9b"} or baseline == "qwen-9b" and checkpoint:
        raise ValueError("Use a pinned MiMo checkpoint or the frozen Qwen baseline")

    cases = _population(backend, partition, perturbations, recovery_from, include_nominal)
    base = deepcopy(base or {})
    if base.get("backend", backend) != backend:
        raise ValueError("Base config selects a different simulator")
    if not isinstance(base.get("tools", {}), dict):
        raise ValueError("The household base config needs a tool settings object")
    policy = _policy(baseline, checkpoint)
    old_model = base.get("policy", {}).get("model", {})
    for field in ("device", "local_files_only"):
        if field in old_model:
            policy["model"][field] = old_model[field]
    defaults = _simulator_config(backend)
    simulator = {**defaults, **base.get("simulator", {}), "mobile_household": True}
    for name in ("source_commit", "robosuite_commit"):
        if name in defaults and simulator[name] != defaults[name]:
            raise ValueError(f"Household simulator requires its pinned {name}")
    tools = base.get("tools", {})
    if any(tools.get(field) for field in ("sets", "include", "exclude")):
        raise ValueError("The household comparison requires the complete shared tool profile")
    config = {
        **base,
        "backend": backend,
        "simulator": simulator,
        "runtime": {"max_controls": 7200, **base.get("runtime", {}), "simulation": True, "max_calls": 64},
        "tools": {**tools, "profile": "mobile-household"},
        "policy": policy,
        "recording": "turns",
        "evaluation": {**base.get("evaluation", {}), "native": False},
        "cases": cases,
    }
    select_cases(config, partition)
    return config
