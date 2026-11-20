"""Paths and environment for the pinned RLinf runtime."""

import json
import os
from pathlib import Path
import subprocess

RLINF_COMMIT = "2348ece3df113874671478be1360ae3115b346e3"
SFT_REPO = "RLinf/RLinf-Pi05-LIBERO-SFT"
SFT_REVISION = "45ccfcc4e28634f1576ebf78cab0fbe2fd82432d"
LIBERO_ASSET = Path("physical-intelligence/libero/norm_stats.json")
CONFIG_DIR = Path(__file__).resolve().with_name("configs")


def runtime_paths(rlinf_root, runtime_python=None):
    root = Path(rlinf_root).expanduser().resolve()
    entry = root / "examples/embodiment/train_embodied_agent.py"
    if not entry.is_file():
        raise ValueError(f"RLinf checkout is missing {entry}")
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    if revision.returncode or revision.stdout.strip() != RLINF_COMMIT:
        raise ValueError(f"RLinf checkout must be pinned to v0.4 ({RLINF_COMMIT}): {root}")
    # Resolving the symlink would bypass the virtual environment it belongs to.
    python = Path(runtime_python or root / ".venv/bin/python").expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"RLinf Python executable is missing: {python}")
    return root, python


def sft_paths(sft):
    snapshot = Path(sft).expanduser().resolve()
    weights, stats = snapshot / "model.safetensors", snapshot / LIBERO_ASSET
    for path in (weights, stats):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Published SFT snapshot file is missing or empty: {path}")
    return snapshot, stats


def runtime_env(rlinf_root):
    root = Path(rlinf_root)
    renderer = os.environ.get("MUJOCO_GL", "egl")
    return {
        # The bounded pilot needs a few workers. Avoid prestarting a worker per host CPU.
        "RAY_OVERRIDE_RESOURCES": '{"CPU": 4}',
        "RAY_enable_worker_prestart": "0",
        "RAY_prestart_worker_first_driver": "0",
        "RAY_num_grpc_internal_threads": "1",
        "RAY_worker_num_grpc_internal_threads": "1",
        "RAY_num_server_call_thread": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **os.environ,
        "EMBODIED_PATH": str(root / "examples/embodiment"),
        "PYTHONPATH": str(root),
        "LIBERO_CONFIG_PATH": str(root.parent / "libero-rlinf"),
        "LIBERO_TYPE": "standard",
        "ROBOT_PLATFORM": "LIBERO",
        "MUJOCO_GL": renderer,
        "PYOPENGL_PLATFORM": renderer,
        "PYTHONUNBUFFERED": "1",
        "HYDRA_FULL_ERROR": "1",
        "RAY_ADDRESS": "local",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }


def write_libero_config(directory, package):
    """Seed a dedicated LIBERO config without importing the simulator."""
    directory = Path(directory)
    package = Path(package).resolve()
    paths = {
        "benchmark_root": package,
        "bddl_files": package / "bddl_files",
        "init_states": package / "init_files",
        "datasets": package.parent / "datasets",
        "assets": package / "assets",
    }
    for key in ("bddl_files", "init_states", "assets"):
        if not paths[key].is_dir():
            raise ValueError(f"LIBERO {key} path is missing: {paths[key]}")
    directory.mkdir(parents=True, exist_ok=True)
    # JSON is accepted by LIBERO's YAML loader.
    (directory / "config.yaml").write_text(json.dumps({key: str(path) for key, path in paths.items()}) + "\n")
    return directory
