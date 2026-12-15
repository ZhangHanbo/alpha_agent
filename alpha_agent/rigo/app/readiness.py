"""Cheap environment checks shared by the console and CLI. Never reset a simulator or contact a model."""

import os
from pathlib import Path
import subprocess

from ..core.installed import verify_installed_alphagym
from ..eval.catalog import T08_TASKS


def _git(root, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Cannot inspect the simulator source revision") from error


def check_worker(config):
    simulator = config.get("simulator", {})
    root = Path(simulator["source_root"]) if simulator.get("source_root") else None
    if root and not root.is_dir():
        raise ValueError("The configured simulator checkout is missing")
    worker = simulator.get("runtime_python")
    if worker and (not Path(worker).is_file() or not os.access(worker, os.X_OK)):
        raise ValueError("The configured simulator Python is missing or cannot be executed")
    if "source_distribution" in simulator:
        if config.get("backend") != "alphagym" or not simulator.get("env_id"):
            raise ValueError("The installed distribution mode requires an AlphaGym env_id")
        verify_installed_alphagym(simulator)
    pin = simulator.get("source_commit")
    if root and pin and (root / ".git").exists():
        current = _git(root, "rev-parse", "HEAD")
        if current != pin:
            raise ValueError(f"Simulator revision {current[:12]} does not match the requested {pin[:12]}")
        if not simulator.get("allow_dirty") and _git(
            root, "status", "--porcelain", "--", "alpha_gym", "pyproject.toml"
        ):
            raise ValueError("The pinned simulator checkout contains uncommitted source changes")
    if worker and simulator.get("task") in T08_TASKS:
        probe = "from importlib.metadata import version; print(version('mplib'))"
        try:
            revision = subprocess.check_output(
                [worker, "-I", "-c", probe], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            revision = ""
        if revision.strip() != "0.1.1":
            raise ValueError("T08 requires MPlib 0.1.1 in the configured worker")
