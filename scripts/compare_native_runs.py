"""Compare native Rigo episode artifacts without rerunning either campaign."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from alpha_agent.rigo.core.jsonio import read_json
from alpha_agent.rigo.recording import read_trace, validate_bundle
from alpha_agent.rigo.recording.commands import safe_file


RESULT_FIELDS = ("status", "controls", "score", "case_identity_sha256", "tool_profile_sha256")


def _receipt_without_clocks(receipt):
    normalized = deepcopy(receipt)
    for section, clock in (("execution", "duration_s"), ("budgets", "wall_s")):
        if section in normalized:
            normalized[section].pop(clock, None)
    return normalized


def _annex_without_clocks(annex):
    if annex.get("cost") is not None:
        annex["cost"].pop("wall_s", None)
    for turn in annex["turns"]:
        turn["receipt"] = _receipt_without_clocks(turn["receipt"])
    return annex


def _episodes(directory):
    if (directory / "manifest.json").is_file():
        return [directory]
    episodes = sorted(path for path in (directory / "episodes").glob("*") if path.is_dir())
    if not episodes:
        raise ValueError(f"No episode directories found in {directory}")
    return episodes


def _read_campaigns(paths):
    cases = {}
    for path in paths:
        for episode in _episodes(path):
            integrity = validate_bundle(episode)
            if not integrity["valid"] or not integrity["complete"]:
                raise ValueError(f"Episode bundle must be valid and complete: {episode}: {integrity['errors']}")
            result = read_json(safe_file(episode, "result.json"))
            case_id = result["case_id"]
            if case_id in cases:
                raise ValueError(f"Duplicate case {case_id!r} in {episode}")
            if result["status"] != "completed" or not isinstance(result["score"], dict):
                raise ValueError(f"Episode has no completed native score: {episode}")
            cases[case_id] = {
                "result": {field: result[field] for field in RESULT_FIELDS},
                "turns": [(turn["call"], _receipt_without_clocks(turn["receipt"])) for turn in read_trace(episode)],
                "annex": _annex_without_clocks(read_json(safe_file(episode, "evaluator-annex.json"))),
            }
    return cases


def compare_campaigns(before, after):
    """Check matching case populations, calls, receipts, and evaluator evidence."""
    baseline, candidate = _read_campaigns(before), _read_campaigns(after)
    missing = sorted(baseline.keys() - candidate.keys())
    extra = sorted(candidate.keys() - baseline.keys())
    differences = {}
    shared = sorted(baseline.keys() & candidate.keys())
    for case in shared:
        old, new = baseline[case], candidate[case]
        changes = [field for field in RESULT_FIELDS if old["result"][field] != new["result"][field]]
        if old["annex"] != new["annex"]:
            changes.append("evaluator_annex")
        if len(old["turns"]) != len(new["turns"]):
            changes.append("turn_count")
        for index, ((old_call, old_receipt), (new_call, new_receipt)) in enumerate(
            zip(old["turns"], new["turns"], strict=False), start=1
        ):
            if old_call != new_call:
                changes.append(f"turn {index} call")
            if old_receipt != new_receipt:
                changes.append(f"turn {index} receipt")
        if changes:
            differences[case] = changes
    return {
        "match": not (missing or extra or differences),
        "cases_compared": len(shared),
        "missing_cases": missing,
        "extra_cases": extra,
        "differences": differences,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        comparison = compare_campaigns(args.before, args.after)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(comparison, indent=2))
    return 0 if comparison["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
