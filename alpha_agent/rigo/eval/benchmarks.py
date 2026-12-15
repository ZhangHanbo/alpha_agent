"""Benchmark populations and frozen run inputs."""

from __future__ import annotations

from importlib.resources import files
import json


ALPHAGYM_REVISION = "49a906c440500cedfa97f3fe6a7abb1f5718259a"
ROBOCASA_REVISION = "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"
BEHAVIOR_REVISION = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
REVISIONS = {"alphagym": ALPHAGYM_REVISION, "robocasa": ROBOCASA_REVISION, "behavior": BEHAVIOR_REVISION}


def _catalog(name):
    return json.loads(files(__package__).joinpath("catalogs", name).read_text(encoding="utf-8"))


def _alphagym(split, smoke):
    populations = {"train": range(1000, 1128), "development": range(10000, 10016), "final": range(20000, 20032)}
    if split not in populations:
        raise ValueError("AlphaGym split must be train, development, or final")
    directions = ("left_to_right", "right_to_left")
    if smoke:
        smoke_seeds = {"train": (1005, 1014), "development": (10005, 10000)}
        resets = zip(smoke_seeds[split], directions, strict=True)
    else:
        resets = ((seed, direction) for seed in populations[split] for direction in directions)
    return [
        {
            "id": f"relay-{seed}-{direction}-{condition}", "seed": seed, "direction": direction,
            "condition": condition, "task_id": direction, "group": condition, "split": split,
        }
        for seed, direction in resets
        for condition in ("nominal", "forced_miss")
    ]


def _robocasa(split, _smoke):
    groups = _catalog("robocasa_target50.json")
    if split == "development":
        return [
            {"id": f"{task}-50000", "seed": 50_000, "task_id": task, "group": "development", "split": "pretrain"}
            for task in ("PickPlaceCounterToCabinet", "OpenDrawer", "CloseDrawer")
        ]
    if split not in {"pretrain", "target", "final"}:
        raise ValueError("RoboCasa split must be development, pretrain, or target")
    scene_split = "pretrain" if split == "final" else split
    start = 100_000 if scene_split == "pretrain" else 200_000
    return [
        {"id": f"{task}-{seed}", "seed": seed, "task_id": task, "group": group, "split": scene_split}
        for group, tasks in groups.items()
        for task in tasks
        for seed in range(start, start + 50)
    ]


def _behavior(split, smoke):
    if split not in {"train", "development", "final"}:
        raise ValueError("BEHAVIOR split must be train, development, or final")
    tasks = _catalog("behavior2026.json")
    if split == "train":
        raise ValueError("Use explicit native train-instance cases for BEHAVIOR data collection")
    source = "public_test"
    instances = range(10) if split == "final" else range(10, 20)
    if smoke:
        tasks, instances = ["turning_on_radio"], range(10, 11)
    return [
        {
            "id": f"{task}-{instance}", "task_id": task, "instance": instance, "seed": 0,
            "split": source, "group": "behavior2026",
        }
        for task in tasks for instance in instances
    ]


def cases_for(suite, split, *, smoke=False):
    if smoke and split not in {"development", "train"}:
        raise ValueError("Smoke populations are restricted to development or train")
    generators = {"alphagym": _alphagym, "robocasa": _robocasa, "behavior": _behavior}
    if suite not in generators:
        raise ValueError(f"Unknown simulator {suite!r}")
    return generators[suite](split, smoke)
