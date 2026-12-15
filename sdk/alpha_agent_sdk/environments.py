"""Lazy access to Alpha Gym. Creating or resetting a world is always explicit."""

from importlib import import_module
from inspect import signature
from typing import Any

from .contracts import EnvironmentDescription, EnvironmentPort, MissingDependencyError

__all__ = ["list_envs", "list_tasks", "describe", "preflight", "make"]


def _gym():
    try:
        return import_module("alpha_gym")
    except ModuleNotFoundError as exc:
        if exc.name != "alpha_gym":
            raise
        raise MissingDependencyError("Install alpha_gym in this Python environment to use environments") from exc


def list_envs() -> list[str]:
    """List the environment IDs supported by the SDK 1.x action contracts."""
    catalog = _gym().list_envs
    return catalog(legacy=True) if "legacy" in signature(catalog).parameters else catalog()


def list_tasks(env_id: str, **options: Any) -> list[str]:
    return _gym().list_tasks(env_id, **options)


def describe(env_id: str) -> EnvironmentDescription:
    return EnvironmentDescription.from_dict(_gym().describe(env_id))


def preflight(env_id: str, *, task: str | None = None, **options: Any) -> EnvironmentDescription:
    """The checked field distinguishes a catalog lookup from a native case check."""
    return EnvironmentDescription.from_dict(_gym().preflight(env_id, task=task, **options))


def make(env_id: str, *, task: str | None = None, **options: Any) -> EnvironmentPort:
    """Return the Alpha Gym Env itself with its native action and transition semantics."""
    return _gym().make_env(env_id, task=task, **options)
