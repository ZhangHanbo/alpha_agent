"""Adapt prompts and responses while inference stays on the host."""

from collections.abc import Callable
from typing import Protocol

from .proposal import Proposal


class ModelAdapter(Protocol):
    def prompt(self, view: dict) -> str: ...
    def parse(self, response: str) -> Proposal | None: ...


class Adapter:
    def prompt(self, view: dict) -> str:
        raise NotImplementedError

    def parse(self, response: str) -> Proposal | None:
        raise NotImplementedError

    def act(self, view: dict, infer: Callable[[str], str]) -> Proposal | None:
        return self.parse(infer(self.prompt(view)))
