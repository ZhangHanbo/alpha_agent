"""Run the Classic LIBERO spatial-0 policy loop and verify its saved Rigo episode."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from alpha_agent.rigo.app.campaign import run_campaign
from alpha_agent.rigo.app.harnesses import harness_config, make_harness_run
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.recording import read_trace, validate_bundle


ROOT = Path(__file__).resolve().parents[1]
CASE = {
    "id": "libero-spatial-0-init0",
    "suite": "libero_spatial",
    "task_id": 0,
    "initial_state_index": 0,
    "seed": 0,
    "split": "development",
}


def configuration(args, metadata):
    synthetic = metadata.get("diagnostic") is True
    if synthetic != args.diagnostic:
        raise ValueError("Use --diagnostic only with the explicitly synthetic policy")
    if not synthetic and metadata.get("policy_id") != "upstream/pi05_libero":
        raise ValueError("The learned smoke requires the upstream/pi05_libero policy")
    if metadata.get("availability") != "available" or not re.fullmatch(
        "[a-f0-9]{64}", str(metadata.get("checkpoint_sha256"))
    ):
        raise ValueError("Expected an available policy with a pinned checkpoint SHA-256")
    if (
        metadata.get("schema") != "hive.learned/v1"
        or metadata.get("output_mode") != "raw_chunk"
        or metadata.get("action_contract") != "libero.normalized_delta7/v1"
        or metadata.get("control_hz") != 20
        or metadata.get("predict_horizon") != 10
        or metadata.get("execute_horizon") != 5
    ):
        raise ValueError("Expected Classic LIBERO 20 Hz raw chunks, ten predicted and five executed controls")
    gym = args.gym.resolve()
    revision = subprocess.check_output(["git", "-C", str(gym), "rev-parse", "HEAD"], text=True).strip()
    simulator = {
        "env_id": "libero_classic",
        "env_task": "libero_spatial/0",
        "runtime_python": os.getenv("RIGO_SIM_LIBERO_PYTHON", str(ROOT / "outputs/rigo-libero-venv/bin/python")),
        "source_root": str(gym),
        "source_commit": revision,
        "allow_dirty": args.allow_dirty,
        "env_options": {
            "source_root": os.getenv("RIGO_SIM_LIBERO_ROOT", str(ROOT / "outputs/rigo-libero-source")),
            "config_root": os.getenv("RIGO_SIM_LIBERO_CONFIG_ROOT", str(ROOT / "outputs/rigo-libero-config")),
        },
        "hive_pi": {
            "protocol": "hive",
            "endpoint": args.endpoint,
            "expected_metadata": metadata,
            "max_chunk_controls": 5,
            "max_speed_mps": 0.25,
        },
    }
    if args.wire_root:
        simulator["env"] = {"PYTHONPATH": os.pathsep.join(map(str, (ROOT, gym, args.wire_root.resolve())))}
    config = {
        "backend": "alphagym",
        "simulator": simulator,
        "cases": [CASE],
        "recording": "turns",
        "tools": {
            "profile": "learned",
            "sets": ["learned"],
            "include": ["vla_act"],
            "providers": {"vla": {"kind": "hive_pi"}},
        },
        "runtime": {
            "max_calls": 4,
            "max_controls": 12,
            "max_controls_per_call": 5,
            "safety": {"workspace": {"frame": "world", "lower_m": [-0.75, -0.75, 0.78], "upper_m": [0.75, 0.75, 1.65]}},
        },
    }
    if args.driver == "scripted":
        config["policy"] = {
            "kind": "scripted",
            "actions": [
                {
                    "tool": "vla_act",
                    "args": {"subgoal": "Pick up the black bowl and place it on the plate", "max_controls": 5},
                }
                for _ in range(2)
            ],
        }
    else:
        config["model"] = {"profile": args.profile}
        config["harness"] = {
            "kind": "agentic_libero",
            "settings": {
                "vision": True,
                "max_turns": 5,
                "instructions": (
                    "Run a two-call simulated policy smoke test. Invoke vla_act with max_controls=5 and the "
                    "task instruction as subgoal. Inspect the new observation and invoke it once more if the "
                    "episode is active and the first command succeeded. Then finish and report only what you see."
                ),
            },
        }
    return config


def audit(directory, metadata, driver):
    validation = validate_bundle(directory)
    result = read_json(directory / "result.json")
    calls = []
    for turn in read_trace(directory):
        if turn["call"]["tool"] != "vla_act":
            continue
        receipt = turn["receipt"]
        execution = receipt["execution"]
        evidence = execution.get("evidence", {})
        calls.append(
            {
                "status": receipt["status"],
                "reason": receipt.get("reason"),
                "request_id": turn["call"]["request_id"],
                "before": turn["call"]["observation_id"],
                "after": receipt["observation_id"],
                "controls": execution["controls"],
                "duration_s": execution.get("duration_s"),
                "verification": receipt["verification"],
                "evidence": evidence,
            }
        )
    score = result.get("score") or {}
    confirmed = 0
    valid = bool(
        validation["valid"]
        and validation["complete"]
        and len(calls) == result.get("calls") == 2
        and result.get("episode_id")
        and result.get("case_id") == CASE["id"]
        and result.get("malformed_calls") == 0
    )
    for index, call in enumerate(calls):
        evidence = call["evidence"]
        valid = valid and (
            call["status"] == "ok"
            and call["verification"]["verdict"] == "met"
            and 0 < call["controls"] <= 5
            and call["before"] != call["after"]
            and (index == 0 or calls[index - 1]["after"] == call["before"])
            and evidence.get("prediction_controls") == 10
            and evidence.get("observation_id") == call["before"]
            and evidence.get("discarded_controls") == 10 - call["controls"]
            and evidence.get("control_step_after") == confirmed + call["controls"]
            and evidence.get("control_step") == confirmed
            and evidence.get("executed_controls") == call["controls"]
            and evidence.get("request_id") == call["request_id"]
            and evidence.get("episode_id") == result["episode_id"]
            and evidence.get("skill_call_id")
            and evidence.get("inference_s", -1) >= 0
        )
        confirmed += call["controls"]
    valid = valid and (
        score.get("control_steps") == confirmed == result["controls"]
        and len({call["evidence"]["skill_call_id"] for call in calls}) == len(calls)
        and len({call["request_id"] for call in calls}) == len(calls)
    )
    return {
        "driver": driver,
        "diagnostic": metadata.get("diagnostic", False),
        "policy_id": metadata["policy_id"],
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "bundle_valid": validation["valid"],
        "protocol_passed": bool(valid),
        "native_score": score,
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Independently pinned policy metadata JSON")
    parser.add_argument("--endpoint", default="ws://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--driver", choices=["agentic_libero", "scripted"], default="agentic_libero")
    parser.add_argument("--local", type=Path, help="Rigo local model profiles for agentic_libero")
    parser.add_argument("--profile", default="commercial-vlm")
    parser.add_argument("--gym", type=Path, default=ROOT.parent / "alpha_gym")
    parser.add_argument("--wire-root", type=Path, help="Optional worker openpi_client/websockets dependency directory")
    parser.add_argument("--diagnostic", action="store_true", help="Explicitly admit the synthetic test policy")
    parser.add_argument("--allow-dirty", action="store_true", help="Record development source digests")
    args = parser.parse_args()
    metadata = read_json(args.metadata)
    config = configuration(args, metadata)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    method = None
    if args.driver == "agentic_libero":
        method = make_harness_run(config, local=args.local)
        config = harness_config(config)
        method.prepare(config, [CASE], output, partition="development")
    _, code = run_campaign(config, [CASE], output, method=method, argv=sys.argv)
    directory = output / "episodes/00000"
    if not (directory / "result.json").exists():
        return 1
    report = audit(directory, metadata, args.driver)
    write_new_json(output / "pi05-smoke.json", report)
    print(json.dumps(report, indent=2))
    return code or int(not report["protocol_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
