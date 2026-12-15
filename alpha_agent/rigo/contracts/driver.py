"""Policy steps exchanged at the application driver boundary."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .context import AgentContext
from .types import ToolCall


@dataclass(frozen=True)
class DriverStep:
    call: ToolCall | dict | None
    escalate: bool = False
    sample: dict | None = None


class Driver(Protocol):
    """A complete driver. The runtime owns request sequencing, budgets and dispatch."""

    def reset(self, seed: int) -> None: ...

    def act(self, context: AgentContext, history: Sequence[dict]) -> DriverStep: ...
