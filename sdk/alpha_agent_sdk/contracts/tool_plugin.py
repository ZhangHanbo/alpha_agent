"""Trusted tool authoring API. An action is data, never a handle to the simulator."""

from dataclasses import dataclass
from typing import Protocol

from .tools import ToolSpec


@dataclass(frozen=True, slots=True)
class ToolAction:
    capability: str
    arguments: dict


@dataclass(frozen=True, slots=True)
class ToolContext:
    observation: dict
    observation_id: str
    remaining_budget: dict
    capabilities: tuple[str, ...]

    def action(self, capability: str, **arguments) -> ToolAction:
        if capability not in self.capabilities:
            raise ValueError(f"Undeclared capability: {capability}")
        return ToolAction(capability, arguments)


class ToolPlugin(Protocol):
    def describe(self) -> ToolSpec | dict: ...
    def execute(self, context: ToolContext, arguments: dict) -> dict | ToolAction: ...
