"""Plugin decisions are data. The host assigns request and observation IDs."""

from typing import NotRequired, TypedDict


class Proposal(TypedDict):
    tool: str
    args: dict
    intent: NotRequired[dict]
    phase: NotRequired[str]
    proposal_id: NotRequired[str]


def propose(tool: str, **args) -> Proposal:
    return {"tool": tool, "args": args}
