"""Qualify source intake and frozen mobile household evaluation inputs."""

import json
from pathlib import Path
import sqlite3

import pytest

from alpha_agent.rigo.eval.catalog import select_cases
from alpha_agent.rigo.experiments.household.cases import BEHAVIOR_FINAL, ROBOCASA_FINAL, TRAIN_TASKS, household_config
from alpha_agent.rigo.experiments.household.report import _matched
from alpha_agent.rigo.experiments.household.sources import _robocasa_motion_segments, inventory


def _catalog(path: Path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE catalog (dataset_id INTEGER, name TEXT, access TEXT, state TEXT, license TEXT,
                              license_url TEXT, project TEXT, missing_since TEXT);
        CREATE TABLE dataset_versions (dataset_id INTEGER, version TEXT, state TEXT, size TEXT,
                                       files INTEGER, formats_json TEXT, source_updated_at TEXT);
        INSERT INTO catalog VALUES (1, 'robocasa365', 'yes', 'active', 'CC BY 4.0', '', 'research', NULL);
        INSERT INTO catalog VALUES (2, 'behavior-1k-2026-challenge-demos', 'yes', 'active', 'MIT', '', 'research', NULL);
        INSERT INTO dataset_versions VALUES (1, 'pretrain-atomic', 'active', '3.9 GiB', 20, '["Parquet"]', '2026-12-11');
        INSERT INTO dataset_versions VALUES (2, 'v3again', 'active', '3 TiB', 20, '["Parquet"]', '2026-12-11');
        """)
    return path


def _sample(root):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "PandaOmron",
                "fps": 20,
                "features": {"observation.state": {"shape": [1]}, "action": {"shape": [2]}},
            }
        )
    )
    parquet.write_table(
        arrow.table({"task_index": [0, 1, 2], "task": ["task instruction", "navigate", "pick"]}),
        root / "meta" / "tasks.parquet",
    )
    data = {
        "episode_index": [3, 3, 3, 4],
        "frame_index": [0, 1, 2, 0],
        "timestamp": [0.0, 0.05, 0.10, 0.0],
        "observation.state": [[0.1]] * 4,
        "action": [[0.1, 0.0]] * 4,
        "task_index": [0] * 4,
        "annotation.human.subtask_stage": [1, 1, 2, 1],
        "subtask_idx": [0, 0, 1, 0],
    }
    parquet.write_table(arrow.table(data), root / "data" / "shard.parquet")
    return root


def test_household_inventory_preserves_source_and_proposes_actions(tmp_path):
    db = _catalog(tmp_path / "catalog.sqlite3")
    before = db.read_bytes()
    source = "robocasa365:pretrain-atomic"
    samples = {source: _sample(tmp_path / "sample")}
    manifest = inventory(db, samples, limit=1)
    assert manifest == inventory(db, samples, limit=1)
    assert db.read_bytes() == before
    assert {row["role"] for row in manifest["sources"]} >= {"train_proposals", "holdout"}
    (episode,) = manifest["samples"][source]["episodes"]
    assert episode["source_episode"] == f"{source}:3"
    assert [segment["proposed_tool"] for segment in episode["proposals"]] == ["navigate", "grasp"]
    assert episode["identity"]["reset_sha256"] is None
    assert len(manifest["samples"][source]["artifacts"]) == 3


def test_household_inventory_never_reads_holdout_samples(tmp_path):
    db = _catalog(tmp_path / "catalog.sqlite3")
    with pytest.raises(ValueError, match="outside the eligible"):
        inventory(db, {"behavior-1k-2026-challenge-demos:v3again": tmp_path / "does-not-exist"}, limit=1)


def test_household_robocasa_raw_commands_are_only_proposals():
    rows = [{"frame_index": index, "action": [0.0] * 12} for index in range(7)]
    for row in rows[1:4]:
        row["action"][7] = 0.5
        row["action"][6] = 1.0
    rows[4]["action"][6] = -1.0
    proposals = _robocasa_motion_segments(rows)
    assert [(p["proposed_tool"], p["evidence"]) for p in proposals] == [
        ("navigate", "base_command_span"),
        ("grasp", "gripper_command_transition"),
        ("place_at", "gripper_command_transition"),
    ]
    assert all("receipt" not in item and "success" not in item for item in proposals)


def test_household_cases_frozen_and_backend_splits():
    source = household_config("robocasa", "train")
    assert set(case["task_id"] for case in source["cases"]) == set(TRAIN_TASKS)
    cases = select_cases(source, "train")
    assert all(case["split"] == "pretrain" for case in cases)
    assert len({case["id"] for case in cases}) == 450
    assert source["policy"]["baseline"] == "mimo-9b"
    assert household_config("robocasa", "final", baseline="qwen-9b")["policy"]["model"]["source"] == "Qwen/Qwen3.5-9B"
    final = household_config("robocasa", "final", perturbations=True)
    assert {case["task_id"] for case in final["cases"]} == set(ROBOCASA_FINAL)
    assert all(case["native_split"] == "target" for case in select_cases(final, "final"))
    behavior = household_config("behavior", "final", perturbations=True)
    clean = [case for case in behavior["cases"] if not case["faults"]]
    assert len(behavior["cases"]) == 120
    assert len(clean) == 60 and {case["task_id"] for case in clean} == set(BEHAVIOR_FINAL)
    assert {case["instance"] for case in clean} == set(range(20))
    assert {case["split"] for case in household_config("behavior", "development")["cases"]} == {"train"}
    with pytest.raises(ValueError, match="RoboCasa pretrain"):
        household_config("behavior", "train")


def test_household_paired_report_requires_realized_reset_evidence():
    cases = {"x": {"task_id": "trash"}}
    rows = {"x": {"status": "completed", "score": {"success": True}}}
    a = {"x": {"realized_reset_sha256": "a" * 64, "runtime_identity_sha256": "b" * 64, "tool_profile_sha256": "c" * 64}}
    b = {"x": {**a["x"], "realized_reset_sha256": "d" * 64}}
    assert _matched(cases, rows, rows, a, b)["unmatched_evidence"] == ["x"]
    for field in ("realized_reset_sha256", "tool_profile_sha256", "runtime_identity_sha256"):
        for value in ("d" * 64, None):
            other = {"x": {**a["x"], field: value}}
            rejected = _matched(cases, rows, rows, a, other)
            assert rejected["status"] == "incomplete" and rejected["success"] is None
    paired = _matched(cases, rows, rows, a, a)
    assert paired["status"] == "completed"
    assert paired["success"] == {"difference": 0, "ci95": [0, 0]}


def test_household_recovery_population_requires_admitted_parents(tmp_path):
    nominal = select_cases(household_config("robocasa", "train"), "train")[:2]
    (tmp_path / "evaluation-plan.json").write_text(json.dumps({"inputs": {"ordered_cases": nominal}}))
    for index in range(2):
        bundle = tmp_path / "episodes" / f"{index:05d}"
        bundle.mkdir(parents=True)
        (bundle / "result.json").write_text(json.dumps({"status": "completed", "score": {"success": True}}))
    (tmp_path / "episodes" / "00000" / "teacher-proof.json").touch()
    (recovery,) = household_config("robocasa", "train", recovery_from=tmp_path)["cases"]
    assert recovery["parent_case_id"] == nominal[0]["id"]
    assert recovery["seed"] == nominal[0]["seed"]
    assert recovery["faults"] == [{"kind": "grasp_miss", "trigger": {"tool": "grasp", "nth": 1}, "params": {}}]
    combined = household_config("robocasa", "train", recovery_from=tmp_path, include_nominal=True)
    assert len(combined["cases"]) == 451 and combined["cases"][-1] == recovery
