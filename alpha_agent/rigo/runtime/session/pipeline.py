"""Pre-check, admission, execution, and verification for a single call."""

from dataclasses import dataclass
from time import monotonic

from ...contracts import EffectClass, ExecutionReport
from ...contracts.events import EventKind
from ..verify import post_verify
from .checks import check_call
from .state import Transition


@dataclass
class Admission:
    envelope: dict
    lease: dict
    risk: float


def run_call(session, call, before):
    checked = check_call(session, call, before)
    session._last_expectation = [item.to_dict() for item in checked.checks.expectation]
    verdicts = checked.verdicts
    if checked.checks.decision not in ("allow", "modify"):
        reason = next(
            (
                item.get("reason")
                for item in verdicts
                if item.get("decision") == checked.checks.decision and not item.get("advisory")
            ),
            None,
        )
        return session._receipt(call, "rejected", verdicts, reason=reason or str(checked.checks.decision))
    if call.phase == "preview":
        return _preview(session, call, before, checked)
    admitted = _admit(session, call, checked)
    if isinstance(admitted, str):
        return session._receipt(call, "rejected", verdicts, reason=admitted)
    native, report, after, previous, commanded = _execute(session, call, before, checked, admitted)
    status, reason = _settle(session, checked, native)
    return _verify(session, call, before, after, checked, native, report, status, reason, previous, commanded)


def _preview(session, call, before, checked):
    if not checked.plan:
        checked.verdicts.append({"layer": "proposal", "decision": "deny", "reason": "preview_unavailable"})
        return session._receipt(call, "rejected", checked.verdicts, reason="preview_unavailable")
    proposal = session._proposals.create(before["id"], checked.signature)
    session.event(
        EventKind.PROPOSAL_CREATED, {"proposal_id": proposal, "plan": checked.plan}, request_id=call.request_id
    )
    return session._receipt(
        call,
        "ok",
        checked.verdicts,
        proposal={"proposal_id": proposal, "plan": checked.plan, "effect": checked.effect.value},
    )


def _admit(session, call, checked):
    risk = max((item.get("risk", 0.0) or 0.0 for item in checked.verdicts if not item.get("advisory")), default=0.0)
    if risk > session._budget.risk:
        checked.verdicts.append({"layer": "risk_budget", "decision": "deny", "reason": "risk_budget_exhausted"})
        return "risk_budget_exhausted"
    budgets = session.budgets
    envelope = checked.checks.envelope.to_dict()
    envelope["max_controls"] = min(int(envelope.get("max_controls", budgets["controls"])), budgets["controls"])
    if budgets["wall_s"] <= 0:
        return "wall_budget"
    duration = min(budgets["wall_s"], envelope.get("max_duration_s", budgets["wall_s"]))
    envelope["max_duration_s"] = duration
    if call.proposal_id is not None:
        session._proposals.consume(call.proposal_id)
    lease = {
        "request_id": call.request_id,
        "expires_monotonic": monotonic() + duration,
        "stop_mode": (checked.spec.recovery or "hold") if checked.spec is not None else "hold",
        "require_control_rate": checked.checks.envelope.max_duration_s is not None,
    }
    if checked.definition is not None and checked.definition.group == "learned":
        lease.update(episode_id=session.episode_id, skill_call_id=call.request_id, observation_id=call.observation_id)
        if session.trial_id is not None:
            lease["trial_id"] = session.trial_id
    if checked.definition is not None and checked.definition.lease is not None:
        lease.update(checked.definition.lease(session._safety))
    return Admission(envelope, lease, risk)


def _execute(session, call, before, checked, admitted):
    previous = session._state
    commanded = checked.effect != EffectClass.NONE or (checked.definition is not None and checked.definition.planner)
    if commanded:
        session._machine.apply(Transition.START)
        session._budget.risk -= admitted.risk
        session._bound.active = (admitted.envelope, admitted.lease)
        session.event(
            EventKind.EXECUTION_STARTED,
            {"tool": call.tool, "controls_before": session.controls},
            request_id=call.request_id,
        )
    started = monotonic()
    try:
        native = session._dispatcher.execute_verified(call.tool, call.args)
    finally:
        session._bound.active = None
    elapsed = monotonic() - started
    after = session.observation
    if after["id"] != before["id"] or after.get("stale"):
        for proposal in session._proposals.expire():
            session.event(EventKind.PROPOSAL_EXPIRED, {"proposal_id": proposal}, request_id=call.request_id)
    evidence = native.get("evidence", {})
    interventions = tuple(evidence.get("supervisor_interventions", []))
    scales = [item["executed_scale"] for item in interventions if "executed_scale" in item]
    report = ExecutionReport(
        controls=native["controls"],
        duration_s=elapsed,
        stop=native.get("reason", "completed"),
        interventions=interventions,
        evidence=evidence,
        scale=min(scales) if scales else None,
    )
    return native, report, after, previous, commanded


def _settle(session, checked, native):
    status, reason = native["status"], native.get("reason")
    stop = session._bound.binding.optional.get("stop")
    if status == "interrupted":
        session._halt("execution_outcome_unknown", "Native execution outcome was unknown")
        if stop is not None:
            try:
                stop("hold")
            except (RuntimeError, OSError):
                pass
        return "unknown", reason
    if reason == "operator_stop":
        session._halt("operator_stop")
        try:
            if stop is not None:
                stop((checked.spec.recovery or "hold") if checked.spec is not None else "hold")
            session._score = session._native_score()
        except (RuntimeError, OSError):
            session._halt("stop_state_unknown", "Stop state unavailable")
        return "aborted", reason
    if reason in ("motion_lease_expired", "envelope_abort", "unsupported_envelope"):
        session._machine.apply(Transition.FAULT)
        status = "aborted"
    elif session._state == "executing":
        session._machine.apply(Transition.SETTLE)
    if not session.finished:
        try:
            session._score = session._native_score()
        except Exception:
            session._halt("score_unavailable", "Native score unavailable")
    return status, reason


def _verify(session, call, before, after, checked, native, report, status, reason, previous, commanded):
    verification = post_verify(checked.checks.expectation, before, after, report)
    if commanded:
        session.event(
            EventKind.EXECUTION_ENDED,
            {
                "status": status,
                "execution": report.to_dict(),
                "verification": verification.to_dict(),
                "controls_after": session.controls,
            },
            request_id=call.request_id,
        )
    for intervention in report.interventions:
        session.event(EventKind.KERNEL_INTERVENTION, intervention, request_id=call.request_id)
    if status == "aborted" and reason != "operator_stop":
        session.event(EventKind.ENVELOPE_ABORT, {"reason": reason}, request_id=call.request_id)
    if session._state != previous:
        session.event(
            EventKind.STATE_CHANGED, {"previous": previous, "state": session._state}, request_id=call.request_id
        )
    if (
        session._state == "faulted"
        and session._safe_recovery(call)
        and status == "ok"
        and verification.verdict == "met"
    ):
        session._machine.apply(Transition.RECOVER)
    definition = checked.definition
    claims = definition.claims(native, after) if definition is not None and definition.claims is not None else ()
    return session._receipt(
        call, status, checked.verdicts, reason=reason, execution=report, verification=verification, claims=claims
    )
