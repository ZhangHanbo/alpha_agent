"""Compare the published SFT policy and a PPO checkpoint through HIVE's evaluator."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .runtime import CONFIG_DIR, runtime_env, runtime_paths, sft_paths, write_libero_config


CASES = CONFIG_DIR / "libero_spatial_cases.jsonl"
HOST = "127.0.0.1"


def _pilot_cases(cases_path):
    from hive.data.toybench.cases import iter_cases

    cases = list(iter_cases(cases_path))
    expected = {(task, state) for task in (0, 1) for state in (1, 2)}
    if (
        len(cases) != len(expected)
        or any(case.get("suite") != "libero_spatial" for case in cases)
        or any(type(case.get(key)) is not int for case in cases for key in ("task_id", "initial_state_index", "seed"))
        or {(case["task_id"], case["initial_state_index"]) for case in cases} != expected
        or any(not isinstance(case["id"], str) or not case["id"] for case in cases)
        or len({case["id"] for case in cases}) != len(expected)
        or any(not 0 <= case["seed"] < 2**32 for case in cases)
    ):
        raise ValueError("Expected four uniquely named LIBERO-Spatial cases for tasks 0–1 and initial states 1–2")
    return cases


def _hive_root():
    from hive.upstream import ROOT

    return ROOT


def _hive_env(output):
    hive_root = _hive_root()
    config = write_libero_config(output / "hive_libero", hive_root / "third_party/libero/libero/libero")
    env = dict(os.environ, LIBERO_CONFIG_PATH=str(config), HIVE_UPSTREAM_ROOT=str(hive_root))
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", env["MUJOCO_GL"])
    no_proxy = env.get("no_proxy", env.get("NO_PROXY", ""))
    env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, [no_proxy, HOST]))
    return env


def _loopback_port():
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return listener.getsockname()[1]


@contextmanager
def _child(command, *, cwd, env, log_path, stop_signal):
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(stop_signal)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _wait_for_server(process, port, timeout):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if (status := process.poll()) is not None:
            raise RuntimeError(f"RLinf policy server exited with status {status} before readiness")
        try:
            with closing(HTTPConnection(HOST, port, timeout=min(1, remaining))) as connection:
                connection.request("GET", "/healthz")
                if connection.getresponse().status == 200 and process.poll() is None:
                    return
        except (OSError, HTTPException):
            pass
        time.sleep(min(0.2, remaining))
    raise TimeoutError(f"RLinf policy server did not become ready within {timeout:g}s")


def _wait_for_evaluation(process, server, timeout):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if (status := server.poll()) is not None:
            raise RuntimeError(f"RLinf policy server exited with status {status} during HIVE evaluation")
        try:
            status = process.wait(timeout=min(0.5, remaining))
        except subprocess.TimeoutExpired:
            continue
        if status != 0:
            raise RuntimeError(f"HIVE evaluation exited with status {status}")
        return
    raise TimeoutError(f"HIVE evaluation exceeded {timeout:g}s")


def _evaluate_arm(checkpoint, norm_stats, output, cases, *, root, python, hive_env, startup_timeout, eval_timeout):
    hive_root = _hive_root()
    port = _loopback_port()
    server_command = [
        str(python), "-u", str(Path(__file__).with_name("serve.py")),
        "--checkpoint", str(checkpoint), "--norm-stats", str(norm_stats), "--port", str(port), "--seed", "0",
    ]
    child_env = runtime_env(root)
    # Import HIVE's source without adding the caller's site-packages to the RLinf process.
    child_env["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (hive_root, hive_root / "third_party/openpi/packages/openpi-client/src", root)
    )
    child_env["HIVE_UPSTREAM_ROOT"] = str(hive_root)
    eval_command = [
        sys.executable, "-u", "-m", "hive.cli", "eval",
        "--config", str(hive_root / "configs/pi05_libero.json"), "--cases", str(cases),
        "--output", str(output), "--remote", f"ws://{HOST}:{port}", "--workers", "1",
        "--no-record-video", "--trace-mode", "gzip",
    ]
    output.mkdir()
    with _child(
        server_command, cwd=root, env=child_env, log_path=output / "server.log", stop_signal=signal.SIGTERM,
    ) as server:
        _wait_for_server(server, port, startup_timeout)
        with _child(
            eval_command, cwd=hive_root, env=hive_env, log_path=output / "eval.log", stop_signal=signal.SIGINT,
        ) as evaluator:
            _wait_for_evaluation(evaluator, server, eval_timeout)


def _arm_results(summary, case_ids):
    from hive.eval.runner import report

    result = json.loads(summary.read_text()) if summary.is_file() else report(summary.parent)
    rows = result["results"]
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() - set(case_ids):
        raise ValueError(f"Unexpected case IDs in {summary}")
    results = {}
    for case_id in case_ids:
        row = by_id.get(case_id, {"status": "missing"})
        result = {"status": row["status"]}
        if row["status"] == "completed" and isinstance(row.get("success"), bool):
            result["success"] = row["success"]
        elif row["status"] == "completed":
            raise ValueError(f"Completed case {case_id} lacks a Boolean success outcome in {summary}")
        elif row.get("error") or row.get("reason"):
            result["error"] = row.get("error") or row["reason"]
        results[case_id] = result
    return results


def compare(*, rlinf_root, runtime_python, sft, checkpoint, output, cases=CASES, startup_timeout=180, eval_timeout=900):
    """Run the same four HIVE rollouts against each checkpoint and save paired outcomes."""
    from hive.eval.metrics import paired_success

    root, python = runtime_paths(rlinf_root, runtime_python)
    sft, norm_stats = sft_paths(sft)
    checkpoint = Path(checkpoint).expanduser().absolute()
    if checkpoint.is_dir():
        checkpoint /= "actor/model_state_dict/full_weights.pt"
    if not checkpoint.is_file() or checkpoint.name != "full_weights.pt":
        raise FileNotFoundError(f"Expected an RLinf full_weights.pt checkpoint at {checkpoint}")
    if any(not math.isfinite(value) or value <= 0 for value in (startup_timeout, eval_timeout)):
        raise ValueError("Evaluation timeouts must be finite and positive")
    cases = _pilot_cases(cases)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    case_path = output / "cases.jsonl"
    case_path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    case_ids = [case["id"] for case in cases]
    hive_env = _hive_env(output)

    evidence = {"case_manifest": case_path.name, "evaluation_seed": 0, "norm_stats": str(norm_stats), "arms": {}}
    for label, weights in (("sft", sft), ("ppo", checkpoint)):
        arm = output / label
        summary = arm / "rollouts/summary.json"
        run = {"checkpoint": str(weights), "summary": str(summary.relative_to(output))}
        try:
            _evaluate_arm(
                weights, norm_stats, arm, case_path, root=root, python=python, hive_env=hive_env,
                startup_timeout=startup_timeout, eval_timeout=eval_timeout,
            )
        except (OSError, ValueError, RuntimeError) as error:
            run["error"] = str(error)
        try:
            run["cases"] = _arm_results(summary, case_ids)
        except (OSError, KeyError, ValueError) as error:
            run["results_error"] = str(error)
            run["cases"] = {case_id: {"status": "missing"} for case_id in case_ids}
        evidence["arms"][label] = run

    sft_results = evidence["arms"]["sft"]["cases"]
    ppo_results = evidence["arms"]["ppo"]["cases"]
    paired_ids = [
        case_id for case_id in case_ids if sft_results[case_id]["status"] == ppo_results[case_id]["status"] == "completed"
    ]
    paired = paired_success(
        [ppo_results[case_id]["success"] for case_id in paired_ids],
        [sft_results[case_id]["success"] for case_id in paired_ids],
    )
    evidence["paired"] = {
        "case_ids": paired_ids, "ppo_only": paired["left_only"], "sft_only": paired["right_only"],
        "ppo_minus_sft_success_rate": paired["rate_difference"],
    }
    complete = len(paired_ids) == len(case_ids) and all("error" not in arm for arm in evidence["arms"].values())
    evidence["status"] = "completed" if complete else "incomplete"
    (output / "comparison.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def add_arguments(parser):
    parser.add_argument("--rlinf-root", required=True, type=Path)
    parser.add_argument("--runtime-python", type=Path)
    parser.add_argument("--sft", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=CASES, help="Defaults to the four packaged LIBERO-Spatial cases")
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--eval-timeout", type=float, default=900)


def run(args):
    evidence = compare(
        rlinf_root=args.rlinf_root, runtime_python=args.runtime_python, sft=args.sft, checkpoint=args.checkpoint,
        output=args.output, cases=args.cases, startup_timeout=args.startup_timeout, eval_timeout=args.eval_timeout,
    )
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["status"] == "completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        return run(parser.parse_args(argv))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"RLinf pilot evaluation: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
