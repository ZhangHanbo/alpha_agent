"""Structural interfaces for in-process harnesses, separate from isolated plugins."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from .episode import EpisodePort
from .errors import ContractError
from .model import ModelPort
from .tools import ToolPort

HARNESS_VERSION = "rigo.harness/v1"


def is_retired_harness(name):
    return name == "agentic_libero"


def require_active_harness(name):
    # An archived run must never resolve to a different method under its old name.
    if is_retired_harness(name):
        raise ContractError(f"The retired {name} harness ID is reserved for historical runs")


@runtime_checkable
class HostedHarness(Protocol):
    def describe(self) -> dict: ...

    def run_episode(
        self,
        episode: EpisodePort,
        model: ModelPort,
        tools: ToolPort,
        *,
        artifact: dict | None = None,
        settings: dict | None = None,
    ) -> dict: ...


class DevelopmentPort(Protocol):
    def run(self, trial: Callable[[EpisodePort], dict], *, verify: bool = False) -> dict: ...


@runtime_checkable
class PreparingHarness(HostedHarness, Protocol):
    def prepare(
        self, development: DevelopmentPort, model: ModelPort, tools: ToolPort, *, settings: dict | None = None
    ) -> dict: ...
