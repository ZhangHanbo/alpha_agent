"""The controller creates one isolated decision plugin per episode."""

from collections.abc import Callable
from typing import Protocol

from .proposal import Proposal


class DecisionPlugin(Protocol):
    """Return None to finish, or propose one tool authorized by the manifest and view."""

    def act(self, view: dict, infer: Callable[[str], str]) -> Proposal | None: ...
