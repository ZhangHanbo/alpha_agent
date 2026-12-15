"""Qualify Rigo's learning CLI with native LIBERO and a small local CPU model."""

import argparse
from pathlib import Path
import subprocess
import sys

from alpha_agent.rigo.recording.artifacts import read_json, write_new_json
from alpha_agent.rigo.recording import read_trace, validate_bundle


def _rigo(*args, allowed=(0,)):
    command = [sys.executable, "-m", "alpha_agent.cli", "rigo", *(str(value) for value in args)]
    completed = subprocess.run(command, check=False)
    if completed.returncode not in allowed:
        raise subprocess.CalledProcessError(completed.returncode, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-run", required=True, type=Path, help="Output from smoke_libero.py")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deploy.qz.mimo_v26_smoke import build_tiny_mimo_snapshot

    root = args.output.resolve()
    root.mkdir(parents=True)
    parity = args.parity_run.resolve() / "object"
    source = parity / "python" / "episodes" / "00000"
    assert validate_bundle(source)["valid"] and read_json(source / "result.json")["score"]["success"] is True
    config = read_json(parity / "config.json")
    example = config["cases"][0]
    train_case = {**example, "split": "train", "partition": "train"}
    development_case = {
        **example,
        "id": "object-0-init-1",
        "seed": 1,
        "initial_state_index": 1,
        "split": "development",
        "partition": "development",
    }
    config["cases"] = [train_case, development_case]
    config["policy"] = {
        "kind": "scripted",
        "actions": [
            {
                key: value
                for key, value in turn["call"].items()
                if key not in {"contract", "request_id", "observation_id"}
            }
            for turn in read_trace(source)
            if turn.get("call") is not None
        ],
    }
    teacher = root / "teacher.json"
    write_new_json(teacher, config)
    _rigo("collect", "--config", teacher, "--output", root / "collect")
    _rigo(
        "prepare-data",
        "--config",
        teacher,
        "--source",
        root / "collect" / "episodes" / "00000",
        "--output",
        root / "dataset",
    )
    assert read_json(root / "dataset" / "manifest.json")["counts"]["admitted"] == 1

    model = build_tiny_mimo_snapshot(root / "model")
    config["policy"] = {
        "kind": "model",
        "model": {
            "source": str(model),
            "device": "cpu",
            "dtype": "float32",
            "local_files_only": True,
            "max_pixels": 4096,
            "max_prompt_tokens": 8192,
            "lora_target_modules": "qwen3_5",
        },
    }
    config["runtime"]["max_calls"] = 1
    train = root / "train.json"
    write_new_json(train, config)
    _rigo("train", "sft", "--config", train, "--demonstrations", root / "dataset", "--output", root / "sft")
    checkpoint = read_json(root / "sft" / "summary.json")["checkpoint"]
    _rigo(
        "train",
        "grpo",
        "--config",
        train,
        "--sft-checkpoint",
        checkpoint,
        "--output",
        root / "grpo",
        "--rollout-workers",
        2,
        "--group-size",
        2,
        "--max-groups",
        1,
        allowed=(0, 1),
    )
    group = read_json(root / "grpo" / "group-000000.json")
    assert len(group["episodes"]) == 2
    for member in group["episodes"]:
        assert member["status"] == "completed" and member["samples"] and type(member["score"]["success"]) is bool
        assert validate_bundle(root / "grpo" / member["bundle"])["valid"]
    _rigo(
        "train",
        "grpo",
        "--config",
        train,
        "--sft-checkpoint",
        checkpoint,
        "--output",
        root / "grpo-replay",
        "--resume-rollouts",
        root / "grpo",
        "--rollout-workers",
        2,
        "--group-size",
        2,
        "--max-groups",
        1,
        allowed=(0, 1),
    )
    replay = read_json(root / "grpo-replay" / "group-000000.json")
    assert replay["episodes"] == group["episodes"]
    _rigo("training-report", root / "grpo")
    _rigo("eval", "--config", train, "--checkpoint", checkpoint, "--output", root / "evaluation", "--record", "turns")
    result = read_json(root / "evaluation" / "episodes" / "00000" / "result.json")
    assert result["case_id"] == development_case["id"] and result["status"] == "completed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
