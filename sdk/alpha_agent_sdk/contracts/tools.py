"""Tool discovery, requests and evidence returned by the owning executor."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ..plugins.proposal import Proposal as Proposal
from ._record import Record


class ToolSpec(Record):
    name: str
    description: str
    parameters: Record
    returns: Record
    version: int
    units: list[str]
    frame: str | None
    control_limit_arg: str | None
    effect: str
    group: str
    provider: str | None
    requires: list[str]
    preconditions: list[Record]
    postconditions: list[Record]


class ToolCall(Record):
    tool: str
    args: Record
    request_id: str
    observation_id: str
    intent: Record | None
    phase: str
    proposal_id: str | None


class Verification(Record):
    verdict: str
    checks: list[Record]
    hypotheses: list[str]


class ToolReceipt(Record):
    request_id: str | None
    observation_id: str
    status: str
    reason: str | None
    verification: Verification
    verdicts: list[Record]
    execution: Record
    claims: list[Record]
    state: str
    proposal_id: str | None
    evidence: Record
    budgets: Record


@runtime_checkable
class ToolPort(Protocol):
    @property
    def specs(self) -> Sequence[dict]: ...

    @property
    def digest(self) -> str: ...

    def resolve(self, name: str, args: dict) -> tuple[str, dict]: ...
