"""Compatibility definitions for embodiment and planner bindings."""

from typing import Protocol

from .backend import Backend as Backend
from .context import (
    AgentContext as AgentContext,
    Case as Case,
    EmbodimentSpec as EmbodimentSpec,
    FaultSpec as FaultSpec,
)
from .driver import Driver


AgentDriver = Driver


class SnapshotBackend(Backend, Protocol):
    def snapshot(self) -> bytes: ...
    def restore(self, blob: bytes) -> None: ...
