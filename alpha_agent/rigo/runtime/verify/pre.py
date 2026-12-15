"""Ordered, fail-closed admission checks for the shared dispatcher."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from collections.abc import Callable

from jsonschema import Draft202012Validator

from ...contracts import (
    ActionEnvelope,
    AutonomyMode,
    CallPhase,
    Decision,
    EffectClass,
    EmbodimentState,
    Predicate,
    PredicateResult,
    ToolCall,
    ToolSpec,
    Verdict,
    VerdictDecision,
)
from .post import evaluate_predicate


PRE_PHASES = ("schema", "freshness", "mode", "preconditions", "feasibility", "risk", "approval")
_SEVERITY = {decision: rank for rank, decision in enumerate(VerdictDecision)}
_EFFECT_RANK = {effect: rank for rank, effect in enumerate(EffectClass)}
_MODE_RANK = {mode: rank for rank, mode in enumerate(AutonomyMode)}


def combine_verdicts(verdicts):
    """Choose the strongest binding verdict, ignoring advisory evidence."""
    return max(
        (verdict for verdict in verdicts if not verdict.advisory),
        key=lambda verdict: _SEVERITY[verdict.decision],
        default=Verdict("combined", "allow"),
    )


@dataclass(frozen=True)
class PreContext:
    spec: ToolSpec | None
    observation: dict
    mode: AutonomyMode = AutonomyMode.BOUNDED_AUTO
    ceiling: AutonomyMode = AutonomyMode.BOUNDED_AUTO
    simulation: bool = True
    state: EmbodimentState = EmbodimentState.READY
    remaining_calls: int = 64
    remaining_controls: int = 1600
    effect: EffectClass | None = None
    allow_irreversible: bool = False
    approver: Callable[[ToolCall, PreContext], bool] | None = None
    step_approver: Callable | None = None
    expectation: tuple[Predicate, ...] = ()
    preconditions: tuple[Predicate, ...] = ()
    grounding: dict | None = None
    plan: dict | None = None
    available: frozenset[str] | None = None
    recovery_allowed: bool = False
    extra_checks: dict[str, Callable[[ToolCall, PreContext], Verdict]] = field(default_factory=dict)
    validate_args: Callable[[str, dict], bool] | None = None
    require_tool_expectation: bool = False

    def __post_init__(self):
        if self.extra_checks.keys() - set(PRE_PHASES) or any(
            not callable(check) for check in self.extra_checks.values()
        ):
            raise ValueError("Unknown or invalid per-call verifier check")
        object.__setattr__(self, "extra_checks", dict(self.extra_checks))


@dataclass(frozen=True)
class PreCheck:
    effect: EffectClass
    decision: VerdictDecision
    verdicts: tuple[Verdict, ...]
    reason: str = ""
    modified: dict | None = None
    envelope: ActionEnvelope = field(default_factory=ActionEnvelope)
    expectation: tuple[Predicate, ...] = ()

    def to_dict(self):
        return {
            "effect": self.effect,
            "decision": self.decision,
            "reason": self.reason,
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
            "modified": deepcopy(self.modified),
            "envelope": self.envelope.to_dict(),
            "expectation": [item.to_dict() for item in self.expectation],
        }


def _predicate(item, args):
    if isinstance(item, str):
        return Predicate.from_bindings(item, args)
    template = item if isinstance(item, Predicate) else Predicate.from_dict(item)
    return Predicate(
        template.predicate,
        {
            key: args.get(value[1:]) if isinstance(value, str) and value.startswith("$") else value
            for key, value in template.args.items()
        },
    )


def _expectation(call, context):
    if not context.require_tool_expectation and call.intent is not None and call.intent.expectation:
        return call.intent.expectation
    templates = context.expectation or context.spec.postconditions
    return tuple(_predicate(template, call.args) for template in templates)


def _schema(call, context):
    spec = context.spec
    if spec is None or call.tool != spec.name:
        return Verdict("schema", "deny", "tool_unavailable")
    if spec.requires and (context.available is None or not spec.requires <= context.available):
        return Verdict("schema", "deny", "capability_unavailable")
    if context.validate_args is None:
        Draft202012Validator.check_schema(spec.parameters)
        valid = Draft202012Validator(spec.parameters).is_valid(call.args)
    else:
        valid = context.validate_args(call.tool, call.args)
    if not valid:
        return Verdict("schema", "deny", "invalid_arguments")
    return Verdict("schema", "allow")


def _freshness(call, context, effect):
    if context.observation.get("stale") or not context.observation.get("id"):
        return Verdict("freshness", "deny", "stale_observation")
    if call.observation_id != context.observation["id"]:
        return Verdict("freshness", "deny", "stale_observation")
    if type(context.remaining_calls) is not int or context.remaining_calls <= 0:
        return Verdict("freshness", "deny", "call_budget_exhausted")
    if call.phase == CallPhase.COMMIT and effect != EffectClass.NONE:
        if type(context.remaining_controls) is not int or context.remaining_controls <= 0:
            return Verdict("freshness", "deny", "control_budget_exhausted")
    return Verdict("freshness", "allow")


def _mode(call, context, effect):
    mode, ceiling = AutonomyMode(context.mode), AutonomyMode(context.ceiling)
    state = EmbodimentState(context.state)

    def verdict(decision, reason=""):
        return Verdict("mode", decision, reason, effect=effect)

    if _MODE_RANK[mode] > _MODE_RANK[ceiling]:
        return verdict("deny", "mode_above_managed_ceiling")
    if not context.simulation and AutonomyMode.SIM_UNBOUNDED in (mode, ceiling):
        return verdict("deny", "hardware_requires_bounded_mode")
    if state in {EmbodimentState.HALTED, EmbodimentState.EXECUTING}:
        return verdict("deny", "embodiment_unavailable")
    if call.phase == CallPhase.PREVIEW:
        return verdict("allow", "preview_only")
    if state == EmbodimentState.FAULTED and _EFFECT_RANK[effect] >= _EFFECT_RANK[EffectClass.FREE_MOTION]:
        if (
            effect != EffectClass.FREE_MOTION
            or not context.recovery_allowed
            or (call.intent is None or call.intent.decision != Decision.RECOVER)
        ):
            return verdict("deny", "recovery_required")
    if mode in {AutonomyMode.OBSERVE, AutonomyMode.SHADOW} and effect != EffectClass.NONE:
        return verdict("deny", "mode_blocks_effect")
    if mode == AutonomyMode.SUPERVISED and _EFFECT_RANK[effect] >= _EFFECT_RANK[EffectClass.CONTACT]:
        return verdict("ask", "effect_requires_approval")
    if mode == AutonomyMode.BOUNDED_AUTO and effect == EffectClass.IRREVERSIBLE and not context.allow_irreversible:
        return verdict("ask", "irreversible_requires_approval")
    return verdict("allow")


def _preconditions(call, context, effect, expectation):
    if _EFFECT_RANK[effect] >= _EFFECT_RANK[EffectClass.CONTACT] and not expectation:
        return Verdict("preconditions", "needs_evidence", "expectation_required", ("expectation",))
    missing = []
    for item in (*context.spec.preconditions, *context.preconditions):
        predicate = _predicate(item, call.args)
        result = evaluate_predicate(predicate, context.observation)
        if result.result == PredicateResult.VIOLATED:
            return Verdict("preconditions", "deny", "precondition_violated", (predicate.predicate,))
        if result.result == PredicateResult.INCONCLUSIVE:
            missing.append(predicate.predicate)
    if missing:
        return Verdict("preconditions", "needs_evidence", "precondition_unverified", tuple(missing))
    return Verdict("preconditions", "allow")


class PreActionVerifier:
    """Evaluate one request with binding defaults and additional lab checks."""

    def __init__(self, checks=None):
        self._checks = dict(checks or {})
        if self._checks.keys() - set(PRE_PHASES) or any(not callable(check) for check in self._checks.values()):
            raise ValueError("Unknown or invalid verifier check")

    def _hook(self, layer, check, call, context):
        verdict = check(deepcopy(call), context)
        if not isinstance(verdict, Verdict) or verdict.layer != layer:
            raise ValueError("A check must return a verdict for its own layer")
        if not verdict.advisory:
            if verdict.decision == VerdictDecision.MODIFY and not verdict.modified:
                raise ValueError("A modification must tighten an envelope limit")
            if verdict.modified is not None:
                if verdict.decision != VerdictDecision.MODIFY:
                    raise ValueError("Only modify verdicts may include new limits")
                context.spec.envelope.tighten(verdict.modified)
        return verdict

    def _with_hooks(self, layer, call, context, default):
        verdicts = [default] if default is not None else []
        for source in (context.extra_checks, self._checks):
            if layer in source:
                verdict = self._hook(layer, source[layer], call, context)
                verdicts.append(verdict)
                if verdict.decision == VerdictDecision.DENY and not verdict.advisory:
                    break
        binding = [verdict for verdict in verdicts if not verdict.advisory]
        advisory = [verdict for verdict in verdicts if verdict.advisory]
        selected = combine_verdicts(reversed(binding))
        if advisory and selected.decision == VerdictDecision.ALLOW and selected.risk is None:
            # Binding allows never depend on an advisory result, even when it is retained for the trace.
            return advisory[-1]
        if not verdicts:
            return Verdict(layer, "allow")
        limits = {}
        envelope = context.spec.envelope
        for verdict in binding:
            if verdict.modified:
                envelope = envelope.tighten(verdict.modified)
                limits.update({key: envelope.limits[key] for key in verdict.modified})
        risks = [verdict.risk for verdict in binding if verdict.risk is not None]
        return replace(selected, modified=limits or None, risk=max(risks, default=None))

    def _layer(self, layer, base, call, context):
        try:
            default = base()
            if default.decision == VerdictDecision.DENY and not default.advisory:
                return default
            return self._with_hooks(layer, call, context, default)
        except Exception:
            return Verdict(layer, "deny", "check_unavailable")

    def _approval(self, call, context, trail):
        lower = combine_verdicts(trail)
        if lower.decision == VerdictDecision.NEEDS_EVIDENCE:
            return Verdict("approval", "allow", "evidence_required_first", advisory=True)
        try:
            additional = self._with_hooks("approval", call, context, None)
            if not additional.advisory and additional.decision in {
                VerdictDecision.DENY,
                VerdictDecision.NEEDS_EVIDENCE,
            }:
                return additional
            step = context.step_approver is not None and call.phase == CallPhase.COMMIT
            ask = (
                step
                or lower.decision == VerdictDecision.ASK
                or (not additional.advisory and additional.decision == VerdictDecision.ASK)
            )
            if not ask:
                return additional
            if context.approver is None and not step:
                return Verdict("approval", "deny", "approval_unavailable")
            if EmbodimentState(context.state) != EmbodimentState.READY:
                return Verdict("approval", "deny", "approval_requires_safe_state")
            approved = (
                context.step_approver(deepcopy(call), context, [item.to_dict() for item in trail])
                if step
                else context.approver(deepcopy(call), context)
            )
            if isinstance(approved, str) and approved in {"approval_timeout", "approval_superseded", "operator_stop"}:
                return Verdict("approval", "deny", approved)
            if type(approved) is not bool:
                raise ValueError("Approval must be Boolean")
            if not approved:
                return Verdict("approval", "deny", "approval_declined")
            modified = None if additional.advisory else additional.modified
            return Verdict("approval", "allow", "approval_granted", modified=modified, risk=additional.risk)
        except Exception:
            return Verdict("approval", "deny", "check_unavailable")

    def _phase(self, layer, call, context, effect, effect_valid, expectation, trail):
        if layer == "approval":
            return self._approval(call, context, trail), expectation
        if layer == "mode" and not effect_valid:
            return Verdict(layer, "deny", "check_unavailable"), expectation
        if layer == "preconditions":
            try:
                expectation = _expectation(call, context)
            except Exception:
                return Verdict(layer, "deny", "check_unavailable"), expectation

        def feasibility():
            if (
                not context.simulation
                and effect != EffectClass.NONE
                and layer not in self._checks
                and layer not in context.extra_checks
            ):
                return Verdict(layer, "deny", "check_unavailable")
            return Verdict(layer, "allow")

        bases = {
            "schema": lambda: _schema(call, context),
            "freshness": lambda: _freshness(call, context, effect),
            "mode": lambda: _mode(call, context, effect),
            "preconditions": lambda: _preconditions(call, context, effect, expectation),
            "feasibility": feasibility,
            "risk": lambda: Verdict(layer, "allow", "predictor_unavailable", advisory=True),
        }
        verdict = self._layer(layer, bases[layer], call, context)
        if layer == "feasibility" and not context.simulation and effect != EffectClass.NONE and verdict.advisory:
            verdict = Verdict(layer, "deny", "check_unavailable")
        return verdict, expectation

    def check(self, call, context):
        """Run in order; after a denial, later layers perform no checks or side effects."""
        trail = []
        spec = context.spec
        effect = EffectClass.NONE if spec is None else spec.effect
        envelope = ActionEnvelope() if spec is None else spec.envelope
        try:
            call = call if isinstance(call, ToolCall) else ToolCall.from_dict(call)
        except Exception:
            trail.append(Verdict("schema", "deny", "malformed_call"))
        try:
            if context.effect is not None:
                effect = max(effect, EffectClass(context.effect), key=_EFFECT_RANK.get)
            effect_valid = True
        except ValueError:
            effect_valid = False
        expectation = ()
        for layer in PRE_PHASES[len(trail) :]:
            if any(verdict.decision == VerdictDecision.DENY and not verdict.advisory for verdict in trail):
                trail.append(Verdict(layer, "allow", "not_reached", advisory=True))
                continue
            verdict, expectation = self._phase(layer, call, context, effect, effect_valid, expectation, trail)
            trail.append(verdict)

        approved = trail[-1].reason == "approval_granted"
        effective = [item for item in trail if not (approved and item.decision == VerdictDecision.ASK)]
        strongest = combine_verdicts(effective)
        limits = {}
        for verdict in trail:
            if verdict.advisory or not verdict.modified:
                continue
            envelope = envelope.tighten(verdict.modified)
            limits.update({key: envelope.limits[key] for key in verdict.modified})
        decision = strongest.decision
        if decision == VerdictDecision.ALLOW and limits:
            decision = VerdictDecision.MODIFY
        return PreCheck(effect, decision, tuple(trail), strongest.reason, limits or None, envelope, expectation)
