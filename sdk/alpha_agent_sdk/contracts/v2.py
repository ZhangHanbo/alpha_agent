"""The portable experiment contract. A harness has no reset, score or budget setter."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

from .episode import EpisodePort
from .harness import DevelopmentPort
from .model import ModelPort
from .tools import ToolPort

HARNESS_V2 = "rigo.harness/v2"
Artifact: TypeAlias = dict[str, Any]
ExperienceSnapshot: TypeAlias = dict[str, Any]
HarnessResult: TypeAlias = dict[str, Any]


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    name: str
    version: str
    supports_development: bool = False
    supports_debugging: bool = False
    supports_recovery: bool = False
    supports_continual_learning: bool = False
    revisions_verifiable: bool = True


@runtime_checkable
class EpisodePortV2(EpisodePort, Protocol):
    @property
    def remaining_budget(self) -> dict: ...

    def call(self, tool: str, args: dict, *, observation_id: str, request_id: str | None = None) -> dict: ...

    def run_policy(
        self, artifact: Artifact, *, mode: Literal["continue", "restart"] = "continue", request_id: str | None = None
    ) -> dict: ...

    def debugging(self, *, since: float | None = None) -> AbstractContextManager: ...

    def recovery(self, *, cause: str, goal: str) -> AbstractContextManager: ...


@runtime_checkable
class HarnessV2(Protocol):
    def describe(self) -> HarnessSpec: ...

    def run_episode(
        self,
        episode: EpisodePortV2,
        model: ModelPort,
        tools: ToolPort,
        *,
        artifact: Artifact | None,
        experience: ExperienceSnapshot,
        settings: dict,
    ) -> HarnessResult: ...


class PreparingHarnessV2(HarnessV2, Protocol):
    def prepare(
        self,
        development: DevelopmentPort,
        model: ModelPort,
        tools: ToolPort,
        *,
        experience: ExperienceSnapshot,
        settings: dict,
    ) -> Artifact | None: ...
