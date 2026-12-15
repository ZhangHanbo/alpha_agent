"""Request cache, ordered turns, and evaluator logging for one episode."""

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING, Any

from ...contracts import Decision, ToolCall, TraceTurn
from ...contracts.events import EventKind
from ..tools.definitions import definition_for

if TYPE_CHECKING:
    from . import EpisodeSession


class TurnLog:
    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []
        self.requests: dict[str, tuple[str, dict[str, Any]]] = {}
        self.malformed = 0

    def record(
        self, session: "EpisodeSession", turn: TraceTurn, before: dict[str, Any], started: float
    ) -> dict[str, Any]:
        call = turn.call
        assert call is not None
        if call.phase == "commit" and call.tool in session.specs:
            transition = session._breaker.observe(call.tool, turn.receipt.to_dict())
            if transition is not None:
                turn = replace(turn, receipt=replace(turn.receipt, tool_availability=transition))
                session.event(EventKind.TOOL_AVAILABILITY, transition, request_id=call.request_id)
        session.belief.observe(session.observation)
        entry = turn.to_dict(omit_empty_sample=True)
        receipt = entry["receipt"]
        expectations = session._last_expectation if session._dispatcher.mobile else None
        session.belief.record(receipt, call=entry["call"], expectations=expectations)
        entry["belief_revision"] = session.belief.revision
        entry["timing"]["elapsed_s"] = monotonic() - started
        self.history.append(entry)
        receipt["budgets"] = session.budgets
        self._emit(session, call, receipt, before, turn.decision)
        self._record_annex(session, call, receipt, entry)
        return receipt

    def decision(self, call: ToolCall) -> tuple[Decision, str]:
        decision = call.intent.decision if call.intent else None
        inferred = decision is None
        if inferred:
            previous = self.history[-1]["receipt"] if self.history else {}
            definition = definition_for(call.tool)
            if call.phase == "preview" or (definition is not None and definition.gathers_evidence):
                decision = Decision.GATHER
            elif previous.get("status") in {"failed", "aborted"}:
                decision = Decision.RECOVER
            elif previous.get("status") == "rejected":
                decision = Decision.SWITCH
            else:
                decision = Decision.EXECUTE
        return decision, "inferred" if inferred else "declared"

    @staticmethod
    def _emit(session, call, receipt, before, decision):
        if before["id"] != session.observation["id"]:
            session.event(
                EventKind.OBSERVATION_CAPTURED,
                {"observation_id": session.observation["id"]},
                request_id=call.request_id,
            )
        session.event(
            EventKind.BELIEF_UPDATED,
            {"revision": session.belief.revision, "summary": session.belief.summary(384)},
            request_id=call.request_id,
        )
        session.event(EventKind.CALL_FINISHED, {"receipt": receipt, "decision": decision}, request_id=call.request_id)

    @staticmethod
    def _record_annex(session, call, receipt, turn):
        if session._annex:
            events = session._bound.binding.optional.get("events_since_last_turn")
            faults = events() if events else ()
            for fault in faults:
                session.event(EventKind.FAULT_INJECTED, fault, channel="evaluator", request_id=call.request_id)
            label = session._bound.binding.optional.get("evaluator_label")
            truth = label(turn["call"], session._last_expectation, faults) if label else None
            session._annex.record(
                turn["call"],
                receipt,
                faults=faults,
                ground_truth=truth,
                native_score=session._score,
                expectations=session._last_expectation,
            )
