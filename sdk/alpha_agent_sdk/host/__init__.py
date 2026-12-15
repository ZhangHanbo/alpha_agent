"""Lazy bindings for the optional Rigo host."""

from importlib import import_module
from types import ModuleType

from ..contracts import MissingDependencyError


def _binding(name: str) -> ModuleType:
    try:
        return import_module(f"alpha_agent.rigo.interfaces.sdk.{name}")
    except ModuleNotFoundError as exc:
        raise MissingDependencyError(
            f"Missing {exc.name}. Install alpha-agent-sdk[host]==1.2.0 from the release wheelhouse."
        ) from exc
