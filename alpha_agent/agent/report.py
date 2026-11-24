"""Append-only episode evidence, macro metrics, and matched differences."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from math import isfinite
from pathlib import Path
import os
import random
from statistics import mean
from tempfile import NamedTemporaryFile

from .tools import fingerprint


def write_new_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row_metrics(row):
    score = row["score"]
    values = {"success": float(score["success"])}
    for key in ("partial", "normalized_time", "normalized_base_distance", "normalized_eef_distance"):
        value = score.get(key)
        if type(value) in {int, float} and isfinite(value):
            values[key] = float(value)
    for key in ("controls", "calls", "elapsed_s", "failed_calls", "rejected_calls"):
        value = row.get(key)
        if type(value) in {int, float} and isfinite(value):
            values[key] = float(value)
    return values


def _averages(rows):
    columns = defaultdict(list)
    for row in rows:
        for key, value in _row_metrics(row).items():
            columns[key].append(value)
    return {key: mean(values) for key, values in columns.items()}


def _macro(task_metrics):
    columns = defaultdict(list)
    for metrics in task_metrics.values():
        for key, value in metrics.items():
            columns[key].append(value)
    return {key: mean(values) for key, values in columns.items()}


def _read_run(root):
    root = Path(root)
    manifest = read_json(root / "protocol.json")
    identity = {key: value for key, value in manifest.items() if key != "protocol_sha256"}
    if manifest.get("protocol_sha256") != fingerprint(identity):
        raise ValueError("Frozen protocol checksum does not match")
    cases = {case["id"]: case for case in manifest["cases"]}
    if len(cases) != len(manifest["cases"]):
        raise ValueError("Duplicate case IDs in frozen protocol")
    rows = {}
    for index, case_id in enumerate(cases):
        path = root / "episodes" / f"{index:05d}" / "result.json"
        if not path.is_file():
            continue
        try:
            row = read_json(path)
            if row["case_id"] != case_id or row["status"] not in {"completed", "infrastructure_error"}:
                raise ValueError("result does not match the frozen case")
            if row["status"] == "completed" and type(row["score"]["success"]) is not bool:
                raise ValueError("missing native Boolean success")
        except (KeyError, TypeError, ValueError) as error:
            row = {"status": "invalid_record", "error": str(error)}
        rows[case_id] = row
    return manifest, cases, rows


def _rollup(cases, rows):
    grouped = defaultdict(list)
    conditions = defaultdict(list)
    failures = []
    invalid = {}
    missing = []
    forced_cases = []
    recovery = []
    for case_id, case in cases.items():
        if case_id not in rows:
            missing.append(case_id)
        elif rows[case_id]["status"] == "infrastructure_error":
            failures.append(case_id)
        elif rows[case_id]["status"] == "invalid_record":
            invalid[case_id] = rows[case_id]["error"]
        else:
            row = rows[case_id]
            grouped[case["task_id"]].append(row)
            conditions[case["group"]].append(row)
            if case.get("condition") == "forced_miss":
                forced_cases.append(row)
                if row["score"].get("forced_miss") is True:
                    recovery.append(row)
    tasks = {task: _averages(group) for task, group in grouped.items()}
    return {
        "status": "incomplete" if failures or invalid or missing else "completed",
        "expected": len(cases), "completed": sum(map(len, grouped.values())),
        "infrastructure_errors": failures, "invalid_records": invalid, "missing": missing,
        "tasks": tasks, "groups": {name: _averages(group) for name, group in conditions.items()},
        "task_macro": _macro(tasks),
        "demonstrations_verified": sum(
            row.get("demonstration_replay", {}).get("verified", False) for row in rows.values()
        ),
        "forced_cases_completed": len(forced_cases), "forced_misses_injected": len(recovery),
        "recovery_success": mean(row["score"]["success"] for row in recovery) if recovery else None,
    }


def _sample_interval(values, repetitions=2000):
    rng = random.Random(0)
    samples = sorted(
        mean(mean(rng.choices(group, k=len(group))) for group in values)
        for _ in range(repetitions)
    )
    return [samples[int(repetitions * .025)], samples[int(repetitions * .975) - 1]]


def _paired(cases, left, right):
    diffs = defaultdict(list)
    partials = defaultdict(list)
    matched = []
    for case_id, case in cases.items():
        a, b = left.get(case_id, {}), right.get(case_id, {})
        if a.get("status") != "completed" or b.get("status") != "completed":
            continue
        matched.append(case_id)
        diffs[case["task_id"]].append(int(a["score"]["success"]) - int(b["score"]["success"]))
        x, y = a["score"].get("partial"), b["score"].get("partial")
        if type(x) in {int, float} and type(y) in {int, float}:
            partials[case["task_id"]].append(x - y)

    def estimate(values):
        if not values:
            return None
        return {"difference": mean(map(mean, values.values())), "ci95": _sample_interval(values.values())}

    return {
        "case_ids": matched, "success": estimate(diffs), "partial": estimate(partials),
        "status": "completed" if len(matched) == len(cases) else "incomplete",
    }


def report(root, other=None):
    manifest, cases, rows = _read_run(root)
    summary = _rollup(cases, rows)
    preflight = Path(root) / "preflight_error.json"
    if preflight.is_file():
        summary["preflight_error"] = read_json(preflight)["error"]
    allocation = manifest.get("evaluation", {}).get("allocated_gpus", 0)
    if type(allocation) is not int or allocation < 0:
        raise ValueError("allocated_gpus must be a nonnegative integer")
    seconds = sum(row.get("attempt_elapsed_s", 0.0) for row in rows.values())
    successes = sum(row.get("score", {}).get("success", False) for row in rows.values())
    summary["cost"] = {
        "attempt_wall_s": seconds, "allocated_gpu_s": seconds * allocation,
        "allocated_gpu_s_per_success": seconds * allocation / successes if successes else None,
    }
    if other is not None:
        comparison, other_cases, other_rows = _read_run(other)
        if (
            manifest["suite"] != comparison["suite"]
            or tuple(cases.items()) != tuple(other_cases.items())
            or any(manifest[key] != comparison[key] for key in ("benchmark_revision", "simulator", "asset_identity", "budgets"))
        ):
            raise ValueError("Paired reports require the same simulator, assets, ordered cases, and budgets")
        if manifest.get("evaluation", {}).get("native", True) != comparison.get("evaluation", {}).get("native", True):
            raise ValueError("Paired reports require the same native evaluation mode")
        left_runtime, right_runtime = (Path(path) / "runtime.json" for path in (root, other))
        if left_runtime.is_file() and right_runtime.is_file() and read_json(left_runtime) != read_json(right_runtime):
            raise ValueError("Paired reports require matching simulator runtime identities")
        summary["paired"] = _paired(cases, rows, other_rows)
    return summary


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
