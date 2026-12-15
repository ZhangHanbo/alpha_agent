"""Structural interfaces for hosted harnesses. No simulator or transport imports."""

from collections.abc import Callable, Sequence
from typing import Protocol

HARNESS_VERSION = "rigo.harness/v1"
DEFAULT_HARNESS = "agentic_libero"


class Completion(Protocol):
    text: str
    tool_calls: tuple[dict, ...]
    usage: dict


class ModelPort(Protocol):
    @property
    def identity(self) -> dict: ...

    def preflight(self) -> None: ...

    def complete(self, messages: list[dict], *, tools: list[dict] | None = None) -> Completion: ...


class ToolPort(Protocol):
    specs: Sequence[dict]
    digest: str

    def resolve(self, name: str, args: dict) -> tuple[str, dict]: ...


class EpisodePort(Protocol):
    """Public, episode-local capability. The host owns reset, scoring and evidence."""

    @property
    def finished(self) -> bool: ...

    @property
    def simulation(self) -> bool: ...

    def observe(self) -> dict: ...

    def call(self, tool: str, args: dict, *, observation_id: str) -> dict: ...

    def finish(self) -> dict: ...


class Harness(Protocol):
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


class PreparingHarness(Harness, Protocol):
    """Optional, separate development and verification phase for frozen methods."""

    def prepare(
        self, development: DevelopmentPort, model: ModelPort, tools: ToolPort, *, settings: dict | None = None
    ) -> dict: ...
