"""Report matched household comparisons from sealed Rigo episode runs."""

from collections import Counter, defaultdict
from pathlib import Path

from ...core.digest import fingerprint, is_sha256
from ...core.jsonio import read_json
from ...recording import read_trace, validate_bundle
from ...eval.reports import average_metrics, paired_metrics


def _plan(run):
    plan = read_json(run / "evaluation-plan.json")
    unsigned = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != fingerprint(unsigned):
        raise ValueError(f"Household evaluation plan digest mismatch in {run}")
    inputs = plan["inputs"]
    if inputs["backend"] not in {"robocasa", "behavior"} or inputs["tools"].get("profile") != "mobile-household":
        raise ValueError(f"Expected a frozen mobile-household plan in {run}")
    protocol = read_json(run / "protocol.json")
    controls = {
        key: value for key, value in protocol.items() if key not in {"client", "provenance", "comparison_sha256"}
    }
    if protocol.get("comparison_sha256") != fingerprint(controls):
        raise ValueError(f"Household run protocol digest mismatch in {run}")
    if inputs["ordered_cases"] != protocol["ordered_cases"]:
        raise ValueError(f"Run protocol differs from the frozen case order in {run}")
    return inputs, protocol["profiles"]


def _attempt_metrics(bundle, row):
    bad = Counter()
    verified = Counter()
    for turn in read_trace(bundle):
        tool = (turn.get("call") or {}).get("tool")
        if tool not in {"navigate", "grasp", "place_at", "actuate"}:
            continue
        receipt = turn.get("receipt") or {}
        if receipt.get("status") in {"rejected", "failed", "aborted", "interrupted", "unknown"}:
            bad[tool] += 1
        elif (receipt.get("verification") or {}).get("verdict") == "met":
            verified[tool] += 1
    annex = read_json(bundle / "evaluator-annex.json")
    injected = bool(annex.get("initial_faults")) or any(turn.get("injected_faults") for turn in annex.get("turns", ()))
    return {
        **row,
        "tool_failures": dict(bad),
        "verified_tool_effects": dict(verified),
        "fault_injected": injected,
    }


def _episode(run, index, case):
    bundle = run / "episodes" / f"{index:05d}"
    result_path = bundle / "result.json"
    if not result_path.is_file():
        return {"status": "missing"}
    try:
        row = read_json(result_path)
        if row.get("case_id") != case["id"]:
            raise ValueError("Episode result belongs to another case")
        if row.get("status") == "infrastructure_error":
            return {"status": "infrastructure_error"}
        evidence = validate_bundle(bundle)
        if row.get("status") != "completed" or not evidence["valid"] or not evidence["complete"]:
            return {"status": "invalid_or_incomplete"}
        if row.get("reason") in {"host_eof", "host_error", "client_eof", "operator_stop"}:
            return {"status": "invalid_or_incomplete"}
        if not isinstance(row.get("score"), dict) or type(row["score"].get("success")) is not bool:
            raise ValueError("Episode has no Boolean native success result")
        if row["score"].get("scored", True) is not True:
            return {"status": "unscored"}
        if read_json(bundle / "manifest.json")["case"] != case:
            raise ValueError("Episode manifest differs from its frozen household case")
        return _attempt_metrics(bundle, row)
    except (KeyError, OSError, TypeError, ValueError) as error:
        return {"status": "invalid_or_incomplete", "error": str(error)}


def _rollup(cases, rows):
    counts = Counter()
    tools = Counter()
    effects = Counter()
    complete = []
    recovered = []
    issue_cases = {}
    for case_id in cases:
        row = rows[case_id]
        counts[row["status"]] += 1
        if row["status"] != "completed":
            issue_cases[case_id] = row["status"]
            continue
        complete.append(row)
        tools.update(row["tool_failures"])
        effects.update(row["verified_tool_effects"])
        if row["fault_injected"]:
            recovered.append(row)
    return {
        "expected": len(cases),
        "counts": dict(counts),
        "issue_cases": issue_cases,
        "means": average_metrics(complete),
        "failed_tool_calls": dict(tools),
        "verified_tool_effects": dict(effects),
        "faults_injected": len(recovered),
        "recovery_successes": sum(row["score"]["success"] for row in recovered),
    }


def _matched(cases, left, right, left_profiles, right_profiles):
    invalid = []
    selected = {}
    for case_id, case in cases.items():
        if left[case_id]["status"] != "completed" or right[case_id]["status"] != "completed":
            continue
        a, b = left_profiles.get(case_id, {}), right_profiles.get(case_id, {})
        required = ("realized_reset_sha256", "runtime_identity_sha256", "tool_profile_sha256")
        controls = ("mode", "managed_ceiling", "reliability_sha256", "embodiment_sha256", "case_identity_sha256")
        if any(not is_sha256(a.get(key)) or a[key] != b.get(key) for key in required) or any(
            a.get(key) != b.get(key) for key in controls
        ):
            invalid.append(case_id)
        else:
            selected[case_id] = case
    result = paired_metrics(selected, left, right)
    return {
        **result,
        "unmatched_evidence": invalid,
        "status": "completed" if len(selected) == len(cases) else "incomplete",
    }


def report(runs: dict[str, Path], reference: str):
    if reference not in runs or len(runs) < 2:
        raise ValueError("Supply at least two household runs and name a reference run")
    inputs, _ = _plan(runs[reference])
    cases = inputs["ordered_cases"]
    by_condition = defaultdict(dict)
    for case in cases:
        by_condition[case["condition"]][case["id"]] = case
    profiles, results = {}, {}
    for name, run in runs.items():
        observed, profiles[name] = _plan(run)
        if observed != inputs:
            raise ValueError(f"Frozen household evaluation inputs differ for {name}")
        results[name] = {case["id"]: _episode(run, index, case) for index, case in enumerate(cases)}
    conditions = {
        condition: {
            "runs": {name: _rollup(case_map, rows) for name, rows in results.items()},
            "paired": {
                name: _matched(case_map, rows, results[reference], profiles[name], profiles[reference])
                for name, rows in results.items()
                if name != reference
            },
        }
        for condition, case_map in by_condition.items()
    }
    complete = all(pair["status"] == "completed" for row in conditions.values() for pair in row["paired"].values())
    return {
        "version": "rigo.household-report/v1",
        "backend": inputs["backend"],
        "status": "complete" if complete else "incomplete",
        "reference": reference,
        "conditions": conditions,
    }
