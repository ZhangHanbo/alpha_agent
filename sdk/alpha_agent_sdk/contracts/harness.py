"""Structural interfaces for in-process harnesses, separate from isolated plugins."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from .episode import EpisodePort
from .model import ModelPort
from .tools import ToolPort

HARNESS_VERSION = "rigo.harness/v1"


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
