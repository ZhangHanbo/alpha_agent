"""Launch and record the bounded RLinf LIBERO PPO pilot."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .runtime import CONFIG_DIR, RLINF_COMMIT, SFT_REPO, SFT_REVISION, runtime_env, runtime_paths, sft_paths


RECIPE = "libero_spatial_ppo_openpi_pi05"
SFT_WEIGHTS_SHA256 = "4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7"
SFT_STATS_SHA256 = "dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1"
_PREFLIGHT = """
import os
import mujoco
import torch
assert torch.cuda.device_count() == 1, "The pilot requires one visible CUDA GPU"
assert (torch.ones(1, device="cuda") + 1).item() == 2
context = mujoco.GLContext(16, 16)
try:
    context.make_current()
    print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda, os.environ["MUJOCO_GL"], "OK")
finally:
    context.free()
"""
_READ_METRICS = """
import json
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}).Reload()
start, stop = map(int, sys.argv[2:])
metrics = {step: {} for step in range(start, stop)}
for tag in events.Tags()["scalars"]:
    if tag.startswith("train/") or tag in ("time/generate_rollouts", "time/actor_training"):
        for event in events.Scalars(tag):
            if event.step in metrics:
                metrics[event.step][tag] = event.value
for step, values in metrics.items():
    if not any(key.startswith("train/") for key in values):
        raise ValueError(f"Missing PPO metrics for step {step + 1}")
    if not {"time/generate_rollouts", "time/actor_training"} <= values.keys():
        raise ValueError(f"Missing rollout or actor timings for step {step + 1}")
print(json.dumps(metrics, allow_nan=False))
"""


def add_arguments(parser):
    parser.add_argument(
        "--config", type=Path, default=CONFIG_DIR / "pi05_libero_spatial_smoke.json",
        help="Defaults to the packaged LIBERO-Spatial smoke recipe",
    )
    parser.add_argument("--rlinf-root", required=True, type=Path)
    parser.add_argument("--runtime-python", type=Path, help="Defaults to RLinf's .venv/bin/python")
    parser.add_argument("--sft", required=True, type=Path, help="Pinned RLinf LIBERO SFT snapshot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1, help="Total target step, including any resumed steps")
    parser.add_argument("--resume", type=Path, help="A complete RLinf global_step_N directory in this run")
    parser.add_argument("--timeout", type=int, default=1800, help="Maximum seconds for this training attempt")
    parser.add_argument("--dry-run", action="store_true")


def _read_recipe(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or set(value) != {"upstream_config", "overrides"}:
        raise ValueError("RLinf recipe needs upstream_config and overrides")
    if value["upstream_config"] != RECIPE:
        raise ValueError(f"This integration supports {RECIPE}")
    overrides = value["overrides"]
    if not isinstance(overrides, dict) or any(type(item) not in (bool, int, float, str) for item in overrides.values()):
        raise ValueError("RLinf recipe overrides must map Hydra keys to scalar values")
    return value


def _file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _checkpoint(output, step):
    return output / RECIPE / "checkpoints" / f"global_step_{step}"


def _require_checkpoint(path):
    state = path / "actor/dcp_checkpoint"
    weights = path / "actor/model_state_dict/full_weights.pt"
    if not (state / ".metadata").is_file() or not any(state.glob("*.distcp")):
        raise ValueError(f"RLinf training state is incomplete: {state}")
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"RLinf serving weights are missing: {weights}")


def _resume_step(output, resume, steps):
    if resume is None:
        return 0
    try:
        step = int(resume.name.removeprefix("global_step_"))
    except ValueError as error:
        raise ValueError(f"Expected an RLinf global_step_N directory: {resume}") from error
    if step < 1 or resume != _checkpoint(output, step):
        raise ValueError("Resume must point to a checkpoint in the selected output directory")
    if step >= steps:
        raise ValueError("--steps must be greater than the resume step")
    _require_checkpoint(resume)
    return step


def _command(python, root, recipe, output, sft, stats, steps, resume):
    overrides = {
        **recipe["overrides"],
        "runner.max_steps": steps,
        "runner.max_epochs": steps,
        "runner.logger.log_path": str(output),
        "runner.logger.experiment_name": RECIPE,
        "runner.resume_dir": str(resume) if resume else None,
        "actor.model.model_path": str(sft),
        "rollout.model.model_path": str(sft),
        "++actor.model.openpi_data.norm_stats_path": str(stats),
    }
    return [
        str(python), str(root / "examples/embodiment/train_embodied_agent.py"), "--config-name", RECIPE,
        *(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in overrides.items()),
    ]


def _sample_vram(env):
    indices = env["CUDA_VISIBLE_DEVICES"]
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", indices, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
        )
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _run_training(command, root, env, attempt, timeout, status):
    started = time.monotonic()
    with (attempt / "train.log").open("w") as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                sample = _sample_vram(env)
                if sample is not None:
                    status["peak_device_vram_mib"] = max(status["peak_device_vram_mib"] or 0, sample)
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise ValueError(f"RLinf exceeded {timeout} seconds. See {log.name}")
                try:
                    return process.wait(timeout=min(2, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            status["training_elapsed_s"] = time.monotonic() - started
            if process.poll() != 0:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def _prepare_attempt(output, start, steps, manifest):
    path = output / "run.json"
    if start:
        if not path.is_file() or json.loads(path.read_text()) != manifest:
            raise ValueError("Resume requires the original RLinf recipe, SFT snapshot, and runtime")
    else:
        _write_json(path, manifest)
    attempts = output / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"{len(list(attempts.iterdir())) + 1:03d}"
    attempt.mkdir()
    for step in range(start + 1, steps + 1):
        checkpoint = _checkpoint(output, step)
        if not checkpoint.exists():
            continue
        try:
            _require_checkpoint(checkpoint)
        except ValueError:
            # Retain incomplete checkpoint bytes before retrying the same step.
            shutil.move(checkpoint, attempt / f"incomplete_{checkpoint.name}")
        else:
            raise ValueError(f"Checkpoint already exists; resume from that step: {checkpoint}")
    return attempt


def run(args):
    import fcntl

    if args.steps < 1 or args.timeout < 1:
        raise ValueError("RLinf needs positive --steps and --timeout")
    root, python = runtime_paths(args.rlinf_root, args.runtime_python)
    sft, stats = sft_paths(args.sft)
    recipe = _read_recipe(args.config)
    output = args.output.expanduser().resolve()
    resume = args.resume.expanduser().resolve() if args.resume else None
    start = _resume_step(output, resume, args.steps)
    if not resume and output.exists():
        raise ValueError(f"RLinf output already exists: {output}")
    command = _command(python, root, recipe, output, sft, stats, args.steps, resume)
    env = runtime_env(root)
    env["PATH"] = f"{python.parent}:{env['PATH']}"
    compose = [*command, "--cfg", "job", "--resolve"]
    if args.dry_run:
        try:
            return subprocess.run(compose, cwd=root, env=env, timeout=90).returncode
        except subprocess.TimeoutExpired as error:
            raise ValueError("RLinf config composition timed out") from error

    weights_sha, stats_sha = _file_sha256(sft / "model.safetensors"), _file_sha256(stats)
    if (weights_sha, stats_sha) != (SFT_WEIGHTS_SHA256, SFT_STATS_SHA256):
        raise ValueError(f"SFT weights or normalization do not match {SFT_REPO}@{SFT_REVISION}")
    manifest = {
        "rlinf_root": str(root),
        "rlinf_commit": RLINF_COMMIT,
        "runtime_python": str(python),
        "sft": {"repo": SFT_REPO, "revision": SFT_REVISION, "path": str(sft),
                "weights_sha256": weights_sha, "norm_stats_sha256": stats_sha},
        "recipe": recipe,
    }
    if not resume:
        output.mkdir(parents=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = _prepare_attempt(output, start, args.steps, manifest)
        status = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "argv": command,
            "resume": str(resume) if resume else None,
            "target_step": args.steps,
            "renderer": env["MUJOCO_GL"],
            "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
            "peak_device_vram_mib": None,
        }
        status_file = attempt / "status.json"
        _write_json(status_file, status)
        try:
            for argv, filename in ((compose, "resolved.yaml"), ([str(python), "-c", _PREFLIGHT], "preflight.log")):
                with (attempt / filename).open("w") as log, (attempt / "setup.stderr.log").open("a") as errors:
                    code = subprocess.run(argv, cwd=root, env=env, stdout=log, stderr=errors, timeout=90).returncode
                if code:
                    status.update(status="failed", exit_code=code, failed_stage=filename)
                    print(f"RLinf {filename} failed. See {errors.name} and {log.name}", file=sys.stderr)
                    return code
            code = _run_training(command, root, env, attempt, args.timeout, status)
            if code:
                status.update(status="failed", exit_code=code, failed_stage="training")
                print(f"RLinf training failed. See {attempt / 'train.log'}", file=sys.stderr)
                return code
            checkpoint = _checkpoint(output, args.steps)
            _require_checkpoint(checkpoint)
            metrics_log = output / "tensorboard"
            if not list(metrics_log.glob("events.out.tfevents.*")):
                metrics_log /= "all"
            metrics = subprocess.run(
                [str(python), "-c", _READ_METRICS, str(metrics_log), str(start), str(args.steps)],
                cwd=root, env=env, capture_output=True, text=True, timeout=90,
            )
            if metrics.returncode:
                (attempt / "metrics.stderr.log").write_text(metrics.stderr)
                raise ValueError(f"PPO metrics verification failed. See {attempt / 'metrics.stderr.log'}")
            (attempt / "metrics.json").write_text(metrics.stdout)
            status.update(status="completed", exit_code=0, checkpoint=str(checkpoint))
            print(json.dumps({"checkpoint": str(checkpoint), "attempt": str(attempt)}))
            return 0
        except KeyboardInterrupt:
            status.update(status="interrupted", exit_code=130)
            return 130
        except subprocess.TimeoutExpired as error:
            status.update(status="failed", error=str(error))
            raise ValueError(f"RLinf setup or metrics command timed out. See {attempt}") from error
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            status.update(status="failed", error=str(error) or type(error).__name__)
            raise
        finally:
            _write_json(status_file, status)
