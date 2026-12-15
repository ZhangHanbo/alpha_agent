"""Append-only episode evidence, macro metrics, and matched differences."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite
from pathlib import Path
import random
from statistics import mean

from ..core.digest import fingerprint
from ..core.jsonio import read_json


_LOCAL_PATH_FIELDS = {
    "runtime_python",
    "source_root",
    "robosuite_root",
    "rpent_root",
    "rldx_root",
}


def _scored(row):
    score = row.get("score")
    return (
        row.get("status") == "completed"
        and row.get("complete", True) is True
        and row.get("reason") not in {"operator_stop", "host_eof", "host_error", "client_eof"}
        and isinstance(score, dict)
        and score.get("scored", True) is True
        and type(score.get("success")) is bool
    )


def _row_metrics(row):
    score = row["score"]
    values = {"success": float(score["success"])}
    for key in ("partial", "normalized_time", "normalized_base_distance", "normalized_eef_distance"):
        value = score.get(key)
        if type(value) in {int, float} and isfinite(value):
            values[key] = float(value)
    for key in ("controls", "calls", "elapsed_s", "failed_calls", "rejected_calls", "interrupted_calls"):
        value = row.get(key)
        if type(value) in {int, float} and isfinite(value):
            values[key] = float(value)
    return values


def average_metrics(rows):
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
            if row["status"] == "completed" and not _scored(row):
                raise ValueError("missing complete, scored native Boolean success")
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
    tasks = {task: average_metrics(group) for task, group in grouped.items()}
    call_counts = {}
    for metric in ("rejected_calls", "interrupted_calls"):
        counts = [row[metric] for row in rows.values() if type(row.get(metric)) is int and row[metric] >= 0]
        call_counts[metric] = sum(counts) if counts else None
    return {
        "status": "incomplete" if failures or invalid or missing else "completed",
        "expected": len(cases),
        "completed": sum(map(len, grouped.values())),
        "infrastructure_errors": failures,
        "invalid_records": invalid,
        "missing": missing,
        "tasks": tasks,
        "groups": {name: average_metrics(group) for name, group in conditions.items()},
        "task_macro": _macro(tasks),
        "demonstrations_verified": sum(
            row.get("demonstration_replay", {}).get("verified", False) for row in rows.values()
        ),
        "forced_cases_completed": len(forced_cases),
        "forced_misses_injected": len(recovery),
        "recovery_successes": sum(row["score"]["success"] for row in recovery),
        "recovery_success": mean(row["score"]["success"] for row in recovery) if recovery else None,
        **call_counts,
    }


def _sample_interval(values, repetitions=2000):
    rng = random.Random(0)
    samples = sorted(mean(mean(rng.choices(group, k=len(group))) for group in values) for _ in range(repetitions))
    return [samples[int(repetitions * 0.025)], samples[int(repetitions * 0.975) - 1]]


def paired_metrics(cases, left, right):
    diffs = defaultdict(list)
    partials = defaultdict(list)
    matched = []
    for case_id, case in cases.items():
        a, b = left.get(case_id, {}), right.get(case_id, {})
        if not _scored(a) or not _scored(b):
            continue
        matched.append(case_id)
        diffs[case["task_id"]].append(int(a["score"]["success"]) - int(b["score"]["success"]))
        x, y = a["score"].get("partial"), b["score"].get("partial")
        if all(type(value) in {int, float} and isfinite(value) for value in (x, y)):
            partials[case["task_id"]].append(x - y)

    def estimate(values):
        if not values:
            return None
        return {"difference": mean(map(mean, values.values())), "ci95": _sample_interval(values.values())}

    return {
        "case_ids": matched,
        "success": estimate(diffs),
        "partial": estimate(partials),
        "status": "completed" if len(matched) == len(cases) else "incomplete",
    }


def _portable_location_fields(value):
    # Locations are retained in the original files. Revisions and hashes in
    # the runtime and asset identities describe their content for comparison.
    if isinstance(value, list):
        return [_portable_location_fields(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: _portable_location_fields(item) for key, item in value.items() if key not in _LOCAL_PATH_FIELDS}


def _comparison_identity(root, manifest, cases, rows):
    root = Path(root)
    runtime_path = root / "runtime.json"
    tools_path = root / "resolved_tools.json"
    if not runtime_path.is_file() or not tools_path.is_file():
        return None

    runtime = _portable_location_fields(read_json(runtime_path))
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("Strict reports require a nonempty simulator runtime identity")
    profiles = read_json(tools_path)
    tasks = {case["task_id"] for case in cases.values()}
    if not isinstance(profiles, dict) or profiles.keys() != tasks:
        raise ValueError("Strict reports require a resolved tool profile for every task")
    digests = {}
    for task, profile in profiles.items():
        digest = profile.get("sha256") if isinstance(profile, dict) else None
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid resolved tool profile digest for {task}")
        digests[task] = digest
    for case_id, row in rows.items():
        digest = row.get("tool_profile_sha256")
        if digest is not None and digest != digests[cases[case_id]["task_id"]]:
            raise ValueError(f"Episode tool profile digest does not match the resolved profile for {case_id}")

    providers_path = root / "providers.json"
    return {
        "suite": manifest["suite"],
        "ordered_cases": manifest["cases"],
        "benchmark_revision": manifest["benchmark_revision"],
        "simulator": _portable_location_fields(manifest["simulator"]),
        "asset_identity": manifest["asset_identity"],
        "runtime_identity": runtime,
        "tool_profile_digests": digests,
        "provider_identity": _portable_location_fields(read_json(providers_path)) if providers_path.is_file() else {},
        "safety": manifest.get("safety", {}),
        "budgets": manifest["budgets"],
        "native_evaluation": manifest.get("evaluation", {}).get("native", True),
    }


def report(root, other=None, *, strict=False):
    manifest, cases, rows = _read_run(root)
    summary = _rollup(cases, rows)
    preflight = Path(root) / "preflight_error.json"
    if preflight.is_file():
        summary["preflight_error"] = read_json(preflight)["error"]
    allocation = manifest.get("evaluation", {}).get("allocated_gpus", 0)
    if type(allocation) is not int or allocation < 0:
        raise ValueError("allocated_gpus must be a nonnegative integer")
    seconds = sum(row.get("attempt_elapsed_s", 0.0) for row in rows.values())
    successes = sum(row["score"]["success"] for row in rows.values() if _scored(row))
    summary["cost"] = {
        "attempt_wall_s": seconds,
        "allocated_gpu_s": seconds * allocation,
        "allocated_gpu_s_per_success": seconds * allocation / successes if successes else None,
    }
    if strict:
        identity = _comparison_identity(root, manifest, cases, rows)
        summary["comparison_sha256"] = fingerprint(identity) if identity is not None else None
    if other is not None:
        comparison, other_cases, other_rows = _read_run(other)
        if strict:
            other_identity = _comparison_identity(other, comparison, other_cases, other_rows)
            if identity is None or other_identity is None:
                raise ValueError("Strict paired reports require runtime and resolved tool evidence for both runs")
            if summary["comparison_sha256"] != fingerprint(other_identity):
                differences = [
                    key for key in identity if fingerprint(identity[key]) != fingerprint(other_identity[key])
                ]
                raise ValueError(
                    f"Strict paired reports require matching comparison identities. Differing fields: {', '.join(differences)}"
                )
        else:
            if (
                manifest["suite"] != comparison["suite"]
                or tuple(cases.items()) != tuple(other_cases.items())
                or any(
                    manifest[key] != comparison[key]
                    for key in ("benchmark_revision", "simulator", "asset_identity", "budgets")
                )
            ):
                raise ValueError("Paired reports require the same simulator, assets, ordered cases, and budgets")
            if manifest.get("evaluation", {}).get("native", True) != comparison.get("evaluation", {}).get(
                "native", True
            ):
                raise ValueError("Paired reports require the same native evaluation mode")
            left_runtime, right_runtime = (Path(path) / "runtime.json" for path in (root, other))
            if (
                left_runtime.is_file()
                and right_runtime.is_file()
                and read_json(left_runtime) != read_json(right_runtime)
            ):
                raise ValueError("Paired reports require matching simulator runtime identities")
        summary["paired"] = paired_metrics(cases, rows, other_rows)
    return summary
