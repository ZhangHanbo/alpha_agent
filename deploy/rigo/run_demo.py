"""Run the frozen Rigo relay demo in independent oracle, Codex, and training stages."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from alpha_agent.rigo.drivers.baselines import FROZEN_MODELS
from alpha_agent.rigo.eval.benchmarks import cases_for
from alpha_agent.rigo.recording.artifacts import file_sha256, read_json, write_new_json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "alpha_agent/agent/configs/rigo_relay.json"
# Hugging Face LFS digests at the Qwen revision in FROZEN_MODELS.
QWEN_SHARDS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
PROMPT = (
    "Complete the robot task in the Rigo simulator using only the rigo MCP tools. "
    "Call observe first to get the task instruction, scene, and observation ID. "
    "For each action use a fresh request ID and the current observation ID. "
    "Use the returned images and tool receipts to verify progress and recover if needed. "
    "Use observed pixels when grounding targets. Follow the public instructions for parking and placement. "
    "If a release succeeds while the episode remains active, verify the object reached its goal. "
    "Call finish before your final reply, even if the episode is already finished."
)


def agent(*args, check=True):
    return subprocess.run(
        [sys.executable, "-m", "alpha_agent.cli", "agent", *map(str, args)],
        cwd=ROOT,
        check=check,
    )


def verify_collection(directory):
    conditions = set()
    cases = read_json(directory / "protocol.json")["cases"]
    for index, case in enumerate(cases):
        row = read_json(directory / "episodes" / f"{index:05d}" / "result.json")
        if row.get("demonstration_replay", {}).get("verified") and (
            case["condition"] == "nominal" or row["score"].get("forced_miss") is True
        ):
            conditions.add(case["condition"])
    if conditions != {"nominal", "forced_miss"}:
        raise RuntimeError("Rigo training requires replay-verified nominal and forced-miss demonstrations")


def run_training(config, output, device, weights):
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Rigo CUDA training requires a visible CUDA device")
    model = {"device": device, "gradient_checkpointing": True, "lora_target_modules": "qwen3_5"}
    if weights:
        weights = weights.resolve()
        for name, digest in QWEN_SHARDS.items():
            path = weights / name
            if not path.is_file() or file_sha256(path) != digest:
                raise ValueError(f"Staged Qwen snapshot is missing the pinned weight shard {name}")
        revision = FROZEN_MODELS["qwen-4b"]["revision"]
        write_new_json(
            output / "base_weights.json",
            {
                "revision": revision,
                "shards": QWEN_SHARDS,
                "metadata": {
                    path.name: file_sha256(path)
                    for path in sorted(weights.iterdir())
                    if path.is_file() and path.suffix in {".json", ".txt", ".jinja"}
                },
            },
        )
        model.update(source=str(weights), revision=revision, local_files_only=True)
    policy = {"kind": "model", "model": model}
    if not weights:
        policy["baseline"] = "qwen-4b"
    model_config = {**read_json(config), "policy": policy}
    if device.startswith("cuda"):
        model_config["evaluation"] = {**model_config.get("evaluation", {}), "allocated_gpus": 1}
    training_config = output / "qwen.json"
    write_new_json(training_config, model_config)

    for attempt, sft_steps, groups in ((1, 32, 8), (2, 128, 32)):
        stage = output / f"attempt-{attempt}"
        stage.mkdir()
        selection = (
            ["--smoke"]
            if attempt == 1
            else [
                value
                for case in cases_for("alphagym", "train")
                if 1000 <= case["seed"] <= 1015
                for value in ("--case-id", case["id"])
            ]
        )
        demos, sft, grpo = (stage / name for name in ("demonstrations", "sft", "grpo"))
        agent("collect", "--config", config, "--output", demos, *selection)
        verify_collection(demos)
        agent(
            "train",
            "sft",
            "--config",
            training_config,
            "--demonstrations",
            demos / "demonstrations",
            "--output",
            sft,
            "--steps",
            sft_steps,
            "--save-every",
            sft_steps,
        )
        sft_checkpoint = read_json(sft / "summary.json")["checkpoint"]
        outcome = agent(
            "train",
            "grpo",
            "--config",
            training_config,
            "--sft-checkpoint",
            sft_checkpoint,
            "--output",
            grpo,
            "--steps",
            1,
            "--group-size",
            4,
            "--max-groups",
            groups,
            *selection,
            check=False,
        )
        summary = grpo / "summary.json"
        if not summary.is_file():
            return outcome.returncode or 1
        grpo_result = read_json(summary)
        if outcome.returncode:
            if attempt == 1 and grpo_result["status"] in {
                "missing_recovery_replay",
                "insufficient_mixed_reward_groups",
            }:
                continue
            return outcome.returncode

        for name, checkpoint in (("sft", sft_checkpoint), ("grpo", grpo_result["checkpoint"])):
            config_path = output / f"{name}-eval.json"
            write_new_json(config_path, {**model_config, "policy": {**policy, "checkpoint": checkpoint}})
            agent("eval", "--config", config_path, "--smoke", "--output", output / f"{name}-eval")
        agent(
            "report",
            output / "grpo-eval",
            "--compare",
            output / "sft-eval",
            "--strict",
            "--output",
            output / "comparison.json",
        )
        nominal_success = read_json(output / "grpo-eval/summary.json")["groups"]["nominal"]["success"] > 0
        write_new_json(output / "acceptance.json", {"online_update": True, "nominal_success": nominal_success})
        return int(not nominal_success)
    return 1


def used_rigo_only(log_path):
    with log_path.open() as log:
        for line in log:
            if not line.strip():
                continue
            event = json.loads(line)
            item = event.get("item", {})
            if item.get("type") in {"command_execution", "web_search", "collab_tool_call", "file_change"}:
                return False
            if item.get("type") == "mcp_tool_call" and item.get("server") != "rigo":
                return False
    return True


def run_codex(config, output, model):
    executable = shutil.which("codex")
    if not executable:
        raise RuntimeError("Install the Codex CLI to run the external planner stage")
    version = subprocess.check_output([executable, "--version"], text=True).strip()
    client = f"{version} ({model})" if model else version
    # The server starts in a clean working directory. Resolve local config paths
    # before launching it, and instruct the agent to use the MCP surface.
    settings = read_json(config)
    simulator = settings.setdefault("simulator", {})
    for name in ("source_root", "runtime_python"):
        if name in simulator:
            simulator[name] = os.path.abspath(ROOT / Path(simulator[name]).expanduser())
    server_config = output / "server.json"
    write_new_json(server_config, settings)
    case_results = []
    for case in cases_for("alphagym", "development", smoke=True):
        case_id = case["id"]
        run = output / case_id
        server_args = [
            "-m",
            "alpha_agent.cli",
            "agent",
            "serve-mcp",
            "--config",
            str(server_config),
            "--case-id",
            case_id,
            "--output",
            str(run),
            "--client",
            client,
        ]
        server = (
            f"{{command={json.dumps(sys.executable)},args={json.dumps(server_args)},"
            f"env={{PYTHONPATH={json.dumps(str(ROOT))}}},required=true,startup_timeout_sec=90,tool_timeout_sec=330,"
            'default_tools_approval_mode="approve"}'
        )
        log_path = output / f"{case_id}.jsonl"
        with (
            tempfile.TemporaryDirectory(prefix="rigo-codex-") as sandbox,
            log_path.open("w") as log,
            (output / f"{case_id}.stderr.log").open("w") as errors,
        ):
            command = [
                executable,
                "-a",
                "never",
                "exec",
                "--ignore-user-config",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--json",
                "-C",
                sandbox,
                "-c",
                f"mcp_servers.rigo={server}",
            ]
            if model:
                command.extend(("--model", model))
            try:
                outcome = subprocess.run(
                    [*command, PROMPT], stdin=subprocess.DEVNULL, stderr=errors, stdout=log, timeout=900
                )
                exit_code = outcome.returncode
            except subprocess.TimeoutExpired:
                exit_code = 124
        evidence = run / "episodes/00000/result.json"
        result = read_json(evidence) if evidence.is_file() else {"status": "missing_episode_evidence"}
        case_results.append(
            {"case_id": case_id, "codex_exit_code": exit_code, "rigo_only": used_rigo_only(log_path), **result}
        )

    completed = all(
        case["status"] == "completed" and case["codex_exit_code"] == 0 and case["rigo_only"] and case["calls"] > 0
        for case in case_results
    )
    recovery = any(case.get("score", {}).get("forced_miss") and case["score"]["success"] for case in case_results)
    write_new_json(
        output / "summary.json", {"completed": completed, "recovery_success": recovery, "cases": case_results}
    )
    return int(not (completed and recovery))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "codex"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights", type=Path, help="Staged snapshot of the pinned Qwen3.5-4B model")
    parser.add_argument("--codex-model")
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    if args.stage == "smoke":
        agent("eval", "--config", config, "--smoke", "--output", output / "oracle")
        agent("report", output / "oracle", "--strict", "--output", output / "report.json")
        report = read_json(output / "report.json")
        return int(
            not (
                report["completed"] == report["expected"] == 4
                and report["forced_misses_injected"] == report["recovery_successes"] == 2
            )
        )
    if args.stage == "codex":
        return run_codex(config, output, args.codex_model)
    return run_training(config, output, args.device, args.weights)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Rigo demo: {error}", file=sys.stderr)
        raise SystemExit(1) from error
