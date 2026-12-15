"""The planning model is distinct from a learned control policy."""

from typing import Protocol, runtime_checkable

from ._record import Record
from .agent import ComponentIdentity


class ModelIdentity(ComponentIdentity):
    kind: str
    model: str
    fingerprint: str
    images: bool
    tool_calls: bool


class ModelReadiness(Record):
    ready: bool
    identity: ModelIdentity | None
    reason: str | None


class ModelCompletion(Record):
    identity: ModelIdentity
    model: str | None
    latency_s: float
    cost: float | None
    text: str
    tool_calls: list[Record]
    usage: Record


@runtime_checkable
class ModelPort(Protocol):
    @property
    def identity(self) -> ModelIdentity | dict: ...

    def preflight(self) -> ModelReadiness | None: ...

    def complete(
        self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice: str | dict | None = None
    ) -> ModelCompletion: ...
