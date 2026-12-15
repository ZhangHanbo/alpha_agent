"""Small interfaces available inside the isolated plugin worker."""

from collections.abc import Callable
from typing import NotRequired, Protocol, TypedDict

CONTRACT = "rigo.plugin/v1"


class Proposal(TypedDict):
    tool: str
    args: dict
    intent: NotRequired[dict]
    phase: NotRequired[str]
    proposal_id: NotRequired[str]


class DecisionPlugin(Protocol):
    """One object per episode. Return None to finish, or propose one call from view["tools"].

    Declare all needed tool names in rigo.json. An empty list grants no tool calls.
    The host owns observation IDs, request IDs, and the inference and dispatch budgets.
    """

    def act(self, view: dict, infer: Callable[[str], str]) -> Proposal | None: ...


class ModelAdapter(Protocol):
    def prompt(self, view: dict) -> str: ...
    def parse(self, response: str) -> Proposal | None: ...


class Adapter:
    """Implement prompt and parse to use the controller's selected model."""

    def prompt(self, view: dict) -> str:
        raise NotImplementedError

    def parse(self, response: str) -> Proposal | None:
        raise NotImplementedError

    def act(self, view, infer):
        return self.parse(infer(self.prompt(view)))


class Harness:
    """Optional preparation on the first view followed by a stateful decision loop."""

    def prepare(self, view, infer):
        return None

    def act(self, view, infer):
        if not hasattr(self, "artifact"):
            self.artifact = self.prepare(view, infer)
        return self.step(view, infer, self.artifact)

    def step(self, view, infer, artifact):
        raise NotImplementedError


def propose(tool: str, **args) -> Proposal:
    return {"tool": tool, "args": args}
