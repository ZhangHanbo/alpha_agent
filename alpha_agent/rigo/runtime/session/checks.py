"""Assemble the per-call verifier layers and grounded preview context."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from ...contracts.events import EventKind
from ...contracts import EffectClass, ToolSpec, Verdict
from ...core.errors import InvalidCall
from ..tools.definitions import MOBILE_REFS, ToolDefinition
from ..verify import PreContext
from ..verify.pre import PreCheck
from ..mobile import mobile_expectation, placement_precondition
from .proposals import commitment


@dataclass
class CheckedCall:
    checks: PreCheck
    definition: ToolDefinition | None
    spec: ToolSpec | None
    effect: EffectClass
    signature: str
    plan: dict[str, Any]
    verdicts: list[dict[str, Any]]


def _mobile_action(session, tool):
    return tool in MOBILE_REFS or (session._dispatcher.mobile and tool == "grasp")


def check_feasibility(session, call, before, definition, effect, signature, plan, admission):
    if call.proposal_id is not None and not session._proposals.matches(call.proposal_id, signature):
        return Verdict("feasibility", "deny", "stale_or_mismatched_proposal")
    if effect == EffectClass.NONE:
        return Verdict("feasibility", "allow")
    if _mobile_action(session, call.tool) and (not session._simulation or not session._bound.binding.features.bounded):
        return Verdict("feasibility", "deny", "mobile_tool_requires_bounded_simulation")
    try:
        grounding = session._dispatcher.ground_arguments(call.args, call.tool)
    except InvalidCall as error:
        return Verdict("feasibility", "deny", str(error))
    if definition is not None and definition.default_frame is not None:
        grounding.setdefault("frame", definition.default_frame)
    gate = session._safety.assess(call.tool, grounding, before, before["robot"])
    admission.update(gate)
    if gate["decision"] == "deny":
        return Verdict("feasibility", "deny", gate["reason"])
    planner = session._bound.binding.optional.get("plan_motion")
    native = (
        planner(call.tool, deepcopy(grounding))
        if planner and (not session._simulation or call.phase == "preview")
        else None
    )
    if native is not None:
        if not isinstance(native, dict) or native.get("feasible") is not True:
            return Verdict("feasibility", "deny", "native_plan_unavailable")
        plan.update(native)
    elif not session._simulation:
        return Verdict("feasibility", "deny", "independent_feasibility_unavailable")
    elif call.phase == "preview" and definition is not None and definition.default_frame is not None:
        plan.update(
            goal=grounding.get("position"),
            frame=grounding.get("frame"),
            assessment="workspace_only",
            native_constraints_deferred=True,
        )
    elif call.phase == "preview":
        return Verdict("feasibility", "deny", "preview_unavailable")
    return Verdict("feasibility", "allow")


def _expectation(session, definition, spec, call, before):
    if call.tool in MOBILE_REFS:
        if spec is None or not session._tool_set.validate(call.tool, call.args):
            return ()
        try:
            native = session._dispatcher.ground_arguments(call.args, call.tool)
        except InvalidCall:
            return ()
        return mobile_expectation(call.tool, native, before)
    return definition.expectation(spec, call, before) if definition and definition.expectation else ()


def check_call(session, call, before):
    spec = session.specs.get(call.tool)
    current = session.budgets
    definition = session._tool_set.definition(call.tool)
    expectation = _expectation(session, definition, spec, call, before)
    plan = {}
    admission = {}
    effect = spec.effect if spec else EffectClass.NONE
    if definition is not None and definition.effect_rule is not None:
        effect = definition.effect_rule(call.args, before)
    signature = commitment(before["id"], call)

    def feasibility(_, _context):
        return check_feasibility(session, call, before, definition, effect, signature, plan, admission)

    def check_risk(_, _context):
        if definition is not None and definition.group == "learned":
            gate = session._learned_gate.check(before)
            if gate is not None:
                return gate
        shadow = admission.get("shadow", {})
        return Verdict(
            "risk",
            "allow",
            f"shadow_{shadow['status']}" if shadow else "predictor_unavailable",
            advisory=True,
            risk=shadow.get("risk"),
        )

    def check_available(_, _context):
        if session._breaker.state(call.tool) == "disabled":
            return Verdict("schema", "deny", "tool_disabled")
        return Verdict("schema", "allow")

    context = PreContext(
        spec=spec,
        observation=before,
        mode=session._mode,
        ceiling=session._ceiling,
        simulation=session._simulation,
        state=session._state,
        remaining_calls=current["calls"],
        remaining_controls=current["controls"],
        effect=effect,
        allow_irreversible=session._allow_irreversible,
        approver=session._approver,
        step_approver=session._step_approver,
        expectation=expectation,
        preconditions=(placement_precondition(call.args["arm"], before),)
        if call.tool == "place_at" and expectation
        else (),
        plan=plan,
        available=frozenset(session.specs)
        | frozenset(tool.provider for tool in session.specs.values() if tool.provider),
        recovery_allowed=session._safe_recovery(call),
        validate_args=session._tool_set.validate,
        require_tool_expectation=_mobile_action(session, call.tool),
        extra_checks={"schema": check_available, "feasibility": feasibility, "risk": check_risk},
    )
    checked = session._verifier.check(call, context)
    verdicts = [value.to_dict() for value in checked.verdicts]
    for verdict in verdicts:
        session.event(EventKind.VERDICT_LAYER, verdict, request_id=call.request_id)
    return CheckedCall(checked, definition, spec, effect, signature, plan, verdicts)
