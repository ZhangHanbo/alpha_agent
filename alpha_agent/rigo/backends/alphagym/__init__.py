"""Build a pinned AlphaGym Runtime V2 backend for a registered task."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import re
import subprocess

import numpy as np

from ...contracts.open_task import OPEN_TABLETOP_TASK
from .common import ALPHAGYM_REVISION as ALPHAGYM_REVISION, COMPOSITION_TASK as COMPOSITION_TASK
from .common import RELAY_TASK as RELAY_TASK, T08_TASK as T08_TASK, TASKS as TASKS
from .relay import RelayBackend as RelayBackend


AlphaGymBackend = RelayBackend


def _source_identity(config):
    import alpha_gym

    source = Path(alpha_gym.__file__).resolve().parents[1]
    if config.get("source_root") and source != Path(config["source_root"]).expanduser().resolve():
        raise ValueError(f"AlphaGym was imported from {source}, not the configured source root")
    expected = config.get("source_commit", ALPHAGYM_REVISION)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError("AlphaGym source_commit must be a full Git commit SHA")
    allow_dirty = config.get("allow_dirty", False)
    if type(allow_dirty) is not bool:
        raise ValueError("AlphaGym allow_dirty must be Boolean")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], stderr=subprocess.PIPE)

    try:
        revision = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "--binary", "HEAD", "--", "alpha_gym", "pyproject.toml")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z", "--", "alpha_gym")
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("AlphaGym Runtime V2 requires a pinned source checkout") from error
    if revision != expected or (diff or untracked) and not allow_dirty:
        raise ValueError(f"AlphaGym Runtime V2 requires clean source at {expected}")
    identity = {"commit": revision, "numpy": np.__version__, "pybullet": version("pybullet"), "runtime_api": 2}
    if diff or untracked:
        dirty = sha256(diff)
        for raw_path in sorted(filter(None, untracked.split(b"\0"))):
            dirty.update(raw_path + b"\0")
            dirty.update(sha256((source / raw_path.decode()).read_bytes()).digest())
        identity["dirty_diff_sha256"] = dirty.hexdigest()
    return identity


def build(config):
    import pybullet_data

    task = config.get("task", "relay")
    task = TASKS.get(task, task)
    identity = {**_source_identity(config), "task": task}
    if task == T08_TASK:
        from .t08 import build as build_t08

        return build_t08(config, identity=identity)
    if task == OPEN_TABLETOP_TASK:
        from .open_tabletop import OpenTabletopBackend

        return OpenTabletopBackend(_franka_identity(identity, pybullet_data.getDataPath()))
    if task not in {RELAY_TASK, COMPOSITION_TASK}:
        raise ValueError(f"Unknown Rigo AlphaGym task {task!r}")
    if task == COMPOSITION_TASK:
        try:
            from alpha_gym.benchmarks.causal_dual_franka_composition import make_composition_episode
        except ImportError as error:
            raise ValueError("The AlphaGym source pin lacks native composition episode scoring") from error
        from .composition import CompositionBackend

        backend, options = CompositionBackend, {"make_episode": make_composition_episode}
    else:
        backend, options = RelayBackend, {}
    options.update({name: config.get(name, False) for name in ("low_level_contact", "relay_guidance")})
    if any(type(options[name]) is not bool for name in ("low_level_contact", "relay_guidance")):
        raise ValueError("AlphaGym relay options must be Boolean")
    return backend(_franka_identity(identity, pybullet_data.getDataPath()), **options)


def _franka_identity(identity, data_path):
    panda = Path(data_path) / "franka_panda" / "panda.urdf"
    return {**identity, "panda_urdf_sha256": sha256(panda.read_bytes()).hexdigest()}
