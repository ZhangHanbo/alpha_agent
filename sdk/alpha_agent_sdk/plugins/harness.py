"""Stateful per-episode controller inside the isolated plugin worker."""

from collections.abc import Callable
from typing import Any

from .proposal import Proposal


class Harness:
    def prepare(self, view: dict, infer: Callable[[str], str]) -> Any:
        return None

    def act(self, view: dict, infer: Callable[[str], str]) -> Proposal | None:
        if not hasattr(self, "artifact"):
            self.artifact = self.prepare(view, infer)
        return self.step(view, infer, self.artifact)

    def step(self, view: dict, infer: Callable[[str], str], artifact: Any) -> Proposal | None:
        raise NotImplementedError
