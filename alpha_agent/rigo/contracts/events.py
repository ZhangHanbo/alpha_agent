"""Stable event identifiers and payloads used by recordings and playback."""

from enum import StrEnum
import json
from typing import Any, Literal, NotRequired, TypedDict


EventChannel = Literal["public", "operator", "evaluator"]


class EventKind(StrEnum):
    AGENT_ERROR = "agent.error"
    AGENT_MESSAGE = "agent.message"
    AGENT_REQUESTED = "agent.requested"
    AGENT_RESPONDED = "agent.responded"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_RESOLVED = "approval.resolved"
    BELIEF_UPDATED = "belief.updated"
    CALL_FINISHED = "call.finished"
    CALL_RECEIVED = "call.received"
    ENVELOPE_ABORT = "envelope.abort"
    EXECUTION_ENDED = "execution.ended"
    EXECUTION_PROGRESS = "execution.progress"
    EXECUTION_STARTED = "execution.started"
    FAULT_INJECTED = "fault.injected"
    FAULT_SCHEDULED = "fault.scheduled"
    INFRA_ERROR = "infra.error"
    KERNEL_INTERVENTION = "kernel.intervention"
    OBSERVATION_CAPTURED = "observation.captured"
    OPERATOR_NOTE = "operator.note"
    OPERATOR_STOP = "operator.stop"
    OPERATOR_TAKEOVER = "operator.takeover"
    PROPOSAL_CREATED = "proposal.created"
    PROPOSAL_EXPIRED = "proposal.expired"
    SESSION_FINISHED = "session.finished"
    SESSION_STARTED = "session.started"
    STATE_CHANGED = "state.changed"
    TOOL_AVAILABILITY = "tool.availability"
    VERDICT_LAYER = "verdict.layer"

    @property
    def channel(self) -> EventChannel:
        if self in (self.FAULT_INJECTED, self.FAULT_SCHEDULED):
            return "evaluator"
        if self in (self.OPERATOR_NOTE, self.OPERATOR_STOP, self.OPERATOR_TAKEOVER, self.INFRA_ERROR):
            return "operator"
        return "public"


class CallReceived(TypedDict):
    call: dict[str, Any]


class CallFinished(TypedDict):
    receipt: dict[str, Any]
    decision: str


class InfrastructureError(TypedDict):
    message: str
    traceback: str
    remote_traceback: NotRequired[str]


class Event(TypedDict):
    version: Literal["rigo.event/v1"]
    seq: int
    t_wall: str
    t_mono: float
    sim_step: int | None
    sim_time_s: float | None
    episode: str
    request_id: str | None
    channel: EventChannel
    kind: EventKind | str
    payload: dict[str, Any]


def javascript_source() -> str:
    values = json.dumps({kind.name: kind.value for kind in EventKind}, indent=2)
    return f"// Generated from rigo.contracts.events.EventKind.\nexport const EventKind = Object.freeze({values});\n"
