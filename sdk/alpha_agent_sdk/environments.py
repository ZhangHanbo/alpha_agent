"""Lazy access to Alpha Gym. Creating or resetting a world is always explicit."""

from importlib import import_module
from typing import Any

from .contracts import EnvironmentDescription, EnvironmentPort, MissingDependencyError

__all__ = [
    "list_envs",
    "list_tasks",
    "list_instances",
    "list_benchmarks",
    "resolve_case",
    "iter_cases",
    "describe",
    "preflight",
    "make",
]


def _gym():
    try:
        return import_module("alpha_gym")
    except ModuleNotFoundError as exc:
        if exc.name != "alpha_gym":
            raise
        raise MissingDependencyError("Install alpha_gym in this Python environment to use environments") from exc


# The offline SDK 1.2 release includes an older Alpha Gym wheel.
_LEGACY = {
    "dual_franka": "playground.franka",
    "dual_flexiv": "playground.flexiv",
    "autolife": "playground.autolife",
    "libero_classic": "benchmark.libero",
    "libero_pro": "benchmark.libero_pro",
    "behavior_1k": "benchmark.behavior_1k",
    "robocasa365": "benchmark.robocasa365",
}


def _name(env_id):
    gym = _gym()
    return _LEGACY.get(env_id, env_id) if isinstance(env_id, str) and not hasattr(gym, "resolve_case") else env_id


def list_envs(**options: Any) -> list[str]:
    """List canonical environments. Pass legacy=True to reproduce SDK 1.x IDs."""
    gym = _gym()
    if hasattr(gym, "resolve_case"):
        return gym.list_envs(**options)
    legacy = options.pop("legacy", False)
    names: list[str] = gym.list_envs(**options)
    canonical = {old: new for new, old in _LEGACY.items()}
    return names if legacy else [canonical.get(name, name) for name in names]


def list_benchmarks() -> list[str]:
    return _gym().list_benchmarks()


def list_instances(env_id: str, *, task: str, **options: Any) -> list[int | str]:
    return _gym().list_instances(env_id, task=task, **options)


def iter_cases(env_id: str, **options: Any):
    """Yield the installed Gym's ordered public Case v2 population."""
    return _gym().iter_cases(env_id, **options)


def resolve_case(env_id: str, *, task: str, **options: Any):
    """Resolve the native case without opening the simulator."""
    return _gym().resolve_case(env_id, task=task, **options)


def list_tasks(env_id: str, **options: Any) -> list[str]:
    return _gym().list_tasks(_name(env_id), **options)


def describe(env_id: str) -> EnvironmentDescription:
    return EnvironmentDescription.from_dict(_gym().describe(_name(env_id)))


def preflight(env_id: str, *, task: str | None = None, **options: Any) -> EnvironmentDescription:
    """The checked field distinguishes a catalog lookup from a native case check."""
    return EnvironmentDescription.from_dict(_gym().preflight(_name(env_id), task=task, **options))


def make(env_id: str, *, task: str | None = None, **options: Any) -> EnvironmentPort:
    """Return the Alpha Gym Env itself with its native action and transition semantics."""
    return _gym().make_env(_name(env_id), task=task, **options)
