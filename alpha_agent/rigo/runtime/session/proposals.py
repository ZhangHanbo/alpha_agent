"""Observation-scoped commitments for preview and commit."""

from ...contracts import ToolCall
from ...core.digest import fingerprint


def commitment(observation_id: str, call: ToolCall) -> str:
    return fingerprint({"observation_id": observation_id, "tool": call.tool, "args": call.args})


class ProposalBook:
    def __init__(self) -> None:
        self._proposals: dict[str, str] = {}

    def create(self, observation_id: str, signature: str) -> str:
        key = f"{observation_id}-proposal-{len(self._proposals)}"
        self._proposals[key] = signature
        return key

    def matches(self, key: str, signature: str) -> bool:
        return self._proposals.get(key) == signature

    def consume(self, key: str) -> None:
        del self._proposals[key]

    def expire(self) -> tuple[str, ...]:
        expired = tuple(self._proposals)
        self._proposals.clear()
        return expired
