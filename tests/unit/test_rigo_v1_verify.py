from dataclasses import replace
import json

from jsonschema import Draft202012Validator
import pytest

from alpha_agent.rigo.contracts import (
    CONTRACT_VERSION, TOOL_CALL_SCHEMA, ActionEnvelope, ExecutionReport, Predicate, Receipt, ToolCall, ToolSpec,
    TraceTurn, Verdict,
)
from alpha_agent.rigo.runtime.verify import PRE_PHASES, PreActionVerifier, PreContext, evaluate_predicate, post_verify


CALL = {"request_id": "req-1", "observation_id": "obs-1", "tool": "grasp", "args": {"arm": "left", "target": "block"}}
HELD = Predicate("held", {"arm": "left", "ref": "block"})
SPEC = ToolSpec(
    name="grasp", effect="contact", postconditions=("held",), envelope=ActionEnvelope(max_controls=30, max_force_n=4),
    parameters={"type": "object", "required": ["arm", "target"], "properties": {
        "arm": {"enum": ["left", "right"]}, "target": {"type": "string"},
    }, "additionalProperties": False},
)
CONTEXT = PreContext(SPEC, {"id": "obs-1"})


def test_typed_call_and_trace_use_the_same_json_grammar():
    wire = {**CALL, "intent": {"decision": "execute", "expectation": [HELD.to_dict()]}, "proposal_id": "proposal-1"}
    schema = Draft202012Validator(TOOL_CALL_SCHEMA)
    assert schema.is_valid(wire)
    call = ToolCall.from_dict(wire)
    assert json.loads(json.dumps(call.to_dict())) == {**wire, "phase": "commit"}
    malformed = {**CALL, "intent": {"decision": "gather", "expectation": [{"predicate": "held", "args": {"arm": "left"}}]}}
    assert not schema.is_valid(malformed)
    with pytest.raises(ValueError):
        ToolCall.from_dict(malformed)
    invalid_preview = {**wire, "phase": "preview"}
    assert not schema.is_valid(invalid_preview)
    with pytest.raises(ValueError):
        ToolCall.from_dict(invalid_preview)
    receipt = Receipt(call.request_id, "ok", "obs-2", execution=ExecutionReport(controls=5, stop="completed"))
    trace = TraceTurn("obs-1", call, "execute", receipt, 2, sample={"sample_tokens": [2, 3]})
    recorded = json.loads(json.dumps(trace.to_dict()))
    assert recorded["contract"] == CONTRACT_VERSION
    assert recorded["receipt"]["execution"]["controls"] == 5
    assert recorded["call"]["intent"]["expectation"] == [HELD.to_dict()]
    with pytest.raises(ValueError, match="zero|cannot consume"):
        Receipt(call.request_id, "rejected", "obs-1", execution=ExecutionReport(controls=1))


@pytest.mark.parametrize("layer", PRE_PHASES)
def test_every_layer_fails_closed_on_an_exception(layer):
    invoked = []

    def broken(call, context):
        invoked.append(layer)
        raise TimeoutError("private simulator details")

    result = PreActionVerifier({layer: broken}).check(CALL, CONTEXT)
    assert result.decision == "deny"
    assert result.reason == "check_unavailable"
    assert [verdict.layer for verdict in result.verdicts] == list(PRE_PHASES)
    assert result.verdicts[PRE_PHASES.index(layer)].decision == "deny"
    assert all(verdict.reason == "not_reached" for verdict in result.verdicts[PRE_PHASES.index(layer) + 1:])
    assert invoked == [layer]
    assert "private" not in json.dumps(result.to_dict())


def test_mode_previews_never_raise_commit_authority():
    verify = PreActionVerifier({"mode": lambda *_: Verdict("mode", "allow")})
    context = replace(CONTEXT, mode="observe", effect="none")
    assert verify.check(CALL, context).reason == "mode_blocks_effect"
    preview = verify.check({**CALL, "phase": "preview"}, context)
    assert (preview.decision, preview.effect) == ("allow", "contact")
    elevated = verify.check(CALL, replace(CONTEXT, ceiling="supervised"))
    assert elevated.reason == "mode_above_managed_ceiling"
    hardware = replace(CONTEXT, mode="sim_unbounded", ceiling="sim_unbounded", simulation=False)
    assert verify.check(CALL, hardware).reason == "hardware_requires_bounded_mode"
    assert verify.check(CALL, replace(CONTEXT, state="halted")).reason == "embodiment_unavailable"


def test_freshness_approval_and_preconditions_are_checked_before_execution():
    prompts = []

    def approve(call, context):
        prompts.append(context.plan.copy())
        return True

    def feasibility(call, context):
        context.plan["visible_plan"] = True
        return Verdict("feasibility", "allow")

    context = replace(CONTEXT, mode="supervised", approver=approve, plan={}, extra_checks={"feasibility": feasibility})
    verify = PreActionVerifier()
    assert verify.check({**CALL, "observation_id": "stale"}, context).reason == "stale_observation"
    assert verify.check(CALL, replace(context, remaining_controls=0)).reason == "control_budget_exhausted"
    unverified = replace(context, preconditions=(Predicate("visible", {"ref": "block", "camera": "front"}),))
    assert verify.check(CALL, unverified).decision == "needs_evidence"
    deny_approval = {**context.extra_checks, "approval": lambda *_: Verdict("approval", "deny", "expired_proposal")}
    assert verify.check(CALL, replace(context, extra_checks=deny_approval)).reason == "expired_proposal"
    assert not prompts
    assert verify.check(CALL, replace(context, approver=None)).reason == "approval_unavailable"
    decision = verify.check(CALL, context)
    assert decision.decision == "allow"
    assert decision.verdicts[-1].reason == "approval_granted"
    assert prompts == [{"visible_plan": True}]


def test_checks_only_tighten_envelopes_and_shadow_never_denies():
    extra = {"feasibility": lambda *_: Verdict("feasibility", "modify", modified={"max_controls": 12})}
    global_checks = {
        "feasibility": lambda *_: Verdict("feasibility", "modify", modified={"max_controls": 60, "max_force_n": 2}),
        "risk": lambda *_: Verdict("risk", "deny", "high_shadow_risk", advisory=True, risk=0.9),
    }
    admitted = PreActionVerifier(global_checks).check(CALL, replace(CONTEXT, extra_checks=extra))
    assert admitted.decision == "modify"
    assert admitted.modified == {"max_controls": 12, "max_force_n": 2}
    assert admitted.envelope.limits == admitted.modified
    assert admitted.verdicts[-2].risk == 0.9
    unsafe = PreActionVerifier({"risk": lambda *_: Verdict("risk", "modify", modified={"position": [0, 0, 0]})})
    assert unsafe.check(CALL, CONTEXT).reason == "check_unavailable"
    advisory_feasibility = PreActionVerifier({"feasibility": lambda *_: Verdict("feasibility", "allow", advisory=True)})
    assert advisory_feasibility.check(CALL, replace(CONTEXT, simulation=False)).reason == "check_unavailable"


def test_post_verification_uses_observation_and_ranked_hypotheses():
    before = {"id": "obs-1"}
    after = {"id": "obs-2", "robot": {"left": {"held_ref": "block", "in_contact": True}}}
    assert post_verify((HELD,), before, after).verdict == "met"
    assert post_verify((HELD,), before, after | {"id": "obs-1"}).verdict == "inconclusive"
    assert post_verify((HELD,), before, after | {"settled": False}).verdict == "inconclusive"
    empty = {"id": "obs-2", "robot": {"left": {"gripper_open": True, "in_contact": False}}}
    failure = post_verify((HELD,), before, empty, ExecutionReport(controls=12, stop="tracking_stall"))
    assert failure.verdict == "violated"
    assert failure.hypotheses[:2] == ("execution", "physics")
    conflicting = {"id": "obs-2", "robot": {"left": {"held_ref": "block", "gripper_open": True}}}
    assert post_verify((HELD,), before, conflicting).verdict == "inconclusive"
    fake_truth = {"id": "obs-2", "native_score": {"success": True}, "evidence": {"lift_verified": True}}
    assert post_verify((HELD,), before, fake_truth).verdict == "inconclusive"


def test_pose_and_object_predicates_use_measured_frame_and_public_evidence():
    pose = {"frame": "base", "position": [0.2, 0.3, 0.4], "quaternion_wxyz": [1, 0, 0, 0]}
    expected = Predicate("ee_at", {"arm": "left", "pose": pose, "tol": {"position_m": 0.02, "rotation_rad": 0.1}})
    observation = {"robot": {"left": {"frame": "base", "ee_pose_wxyz": [0.2, 0.3, 0.4, -1, 0, 0, 0]}},
                   "objects": {"block": {"position": [0, 0, 0], "supported": True, "visibility": {"front": False}}}}
    assert evaluate_predicate(expected, observation).result == "met"
    other_frame = replace(expected, args={**expected.args, "pose": {**pose, "frame": "world"}})
    assert evaluate_predicate(other_frame, observation).result == "inconclusive"
    assert evaluate_predicate(Predicate("at", {"ref": "block", "region": [0, 0, 0], "tol_m": 0.02}), observation).result == "met"
    assert evaluate_predicate(Predicate("visible", {"ref": "block", "camera": "front"}), observation).result == "violated"
    assert evaluate_predicate(Predicate("supported", {"ref": "block"}), observation).result == "met"
