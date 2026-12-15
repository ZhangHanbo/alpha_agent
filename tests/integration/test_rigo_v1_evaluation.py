import json

import numpy as np
import pytest

from alpha_agent.rigo.runtime.belief import Belief
from alpha_agent.rigo.eval import (
    EvaluatorAnnex,
    FaultAdapter,
    fault_cases_for,
    fault_schedule_digest,
    summarize_evaluations,
)

from tests.fakes import FakeBackend


def relay_fixture():
    observation = {
        "instruction": "Pass the block across the table.",
        "robot": {"left": {"ee_pose_wxyz": [0.2, 0, 0.3, 1, 0, 0, 0], "gripper_width_m": 0.05}},
        "proprio": np.zeros(16),
        "cameras": {"overhead": {"depth": np.ones((8, 8))}},
    }
    return FakeBackend(
        capabilities={"ee_move", "grasp", "gripper_set"},
        observations=dict.fromkeys(range(4), observation),
        outcomes=[{"evidence": {"public": True}}] * 3,
    )


def fault(kind, trigger, **params):
    return {"kind": kind, "trigger": trigger, "params": params}


def test_fault_matrix_freezes_matched_resets_and_schedule_identity():
    cases = fault_cases_for("development", smoke=True)
    assert cases == fault_cases_for("development", smoke=True)
    assert len({case["id"] for case in cases}) == 14
    assert len({(case["seed"], case["task_id"]) for case in cases}) == 2
    assert cases[0]["faults"] == []
    assert fault_schedule_digest(cases[0]) != fault_schedule_digest(cases[1])
    for case in cases:
        assert case["suite"] == "alphagym"
    train_cases = fault_cases_for("train", smoke=True)
    assert {case["seed"] for case in cases}.isdisjoint(case["seed"] for case in train_cases)


def test_sensor_faults_present_only_as_measurements_and_fire_once_on_a_revision():
    native = relay_fixture()
    case = {
        "id": "sensors",
        "faults": [
            fault("depth_holes", {"observation": 1}, camera="overhead", center_px=[3, 4], radius_px=1),
            fault("gripper_width_noise", {"tool": "gripper_set", "nth": 1}, offset_m=0.01),
        ],
    }
    adapter = FaultAdapter(native, case)
    observation = adapter.reset()
    assert np.count_nonzero(observation["cameras"]["overhead"]["depth"] == 0) == 9
    assert (native.observe()["cameras"]["overhead"]["depth"] == 1).all()
    assert "faults" not in observation and "faults" not in native.last_case
    assert adapter.observe() is observation
    (event,) = adapter.events_since_last_turn()
    assert event["effect"] == {"camera": "overhead", "valid_depth_pixels_removed": 9}
    assert adapter.events_since_last_turn() == []

    receipt = adapter.execute("gripper_set", {"arm": "left", "width_m": 0.07}, max_controls=15)
    assert receipt == {"status": "ok", "controls": 1, "evidence": {"public": True}}
    after = adapter.observe()
    assert after["robot"]["left"]["gripper_width_m"] == pytest.approx(0.06)
    assert after["proprio"][7] == pytest.approx(0.06)
    assert native.observe()["robot"]["left"]["gripper_width_m"] == 0.05
    assert adapter.events_since_last_turn()[0]["family"] == "feedback"
    adapter.execute("gripper_set", {"arm": "left", "width_m": 0.06}, max_controls=15)
    assert adapter.observe()["robot"]["left"]["gripper_width_m"] == 0.05


@pytest.mark.parametrize(("kind", "tool"), [("tool_timeout", "grasp"), ("tracking_stall", "ee_move")])
def test_blocking_faults_return_known_zero_control_failures(kind, tool):
    native = relay_fixture()
    adapter = FaultAdapter(native, {"id": "blocking", "faults": [fault(kind, {"tool": tool, "nth": 1})]})
    adapter.reset()
    target = {"position": [0.3, 0, 0.3]} if tool == "ee_move" else {"target": "block"}
    args = {"arm": "left", **target}
    receipt = adapter.execute(tool, args, max_controls=5)
    assert receipt == {"status": "failed", "controls": 0, "reason": kind}
    assert native.commands == []
    assert adapter.events_since_last_turn()[0]["effect"] == {"native_command_sent": False}
    assert adapter.execute(tool, args, max_controls=5)["status"] == "ok"
    assert len(native.commands) == 1


def test_scaled_motion_still_dispatches_and_miss_requires_native_evidence():
    native = relay_fixture()
    adapter = FaultAdapter(
        native,
        {
            "id": "actuation",
            "faults": [
                fault("actuator_scale", {"tool": "ee_move", "nth": 1}, factor=0.5),
                fault("grasp_miss", {"tool": "grasp", "nth": 1}),
            ],
        },
    )
    adapter.reset()
    assert native.last_case["condition"] == "forced_miss"
    args = {"arm": "left", "position": [0.4, 0, 0.3]}
    receipt = adapter.execute("ee_move", args, max_controls=5)
    assert receipt == {"status": "ok", "controls": 1, "evidence": {"public": True}}
    assert native.commands[0][1]["position"] == pytest.approx([0.3, 0, 0.3])
    assert args["position"] == [0.4, 0, 0.3]
    assert adapter.events_since_last_turn()[0]["kind"] == "actuator_scale"
    receipt = adapter.execute("grasp", {"arm": "left"}, max_controls=5)
    assert receipt == {"status": "failed", "controls": 1, "reason": "grasp_not_verified"}
    assert adapter.events_since_last_turn()[0]["effect"]["native_miss_injected"] is True
    adapter.execute("grasp", {"arm": "left"}, max_controls=5)
    assert adapter.events_since_last_turn() == []


def test_fault_schedule_rejects_unsupported_unsafe_scaling():
    case = {"id": "calibration", "faults": [fault("actuator_scale", {"tool": "ee_move", "nth": 3}, factor=2)]}
    with pytest.raises(ValueError, match="strictly between"):
        FaultAdapter(relay_fixture(), case).reset()


def test_annex_pairs_after_fault_decisions_and_preserves_unknown_truth(tmp_path):
    case = {"id": "known", "faults": [fault("tool_timeout", {"tool": "grasp", "nth": 1})]}
    adapter = FaultAdapter(relay_fixture(), case)
    adapter.reset()
    outcome = adapter.execute("grasp", {"arm": "left"}, max_controls=5)
    annex = EvaluatorAnnex(case)
    annex.record(
        {"id": "first", "tool": "grasp", "args": {"arm": "left"}}, outcome, faults=adapter.events_since_last_turn()
    )
    expectation = {"predicate": "held", "args": {"arm": "right", "ref": "target-1"}}
    annex.record(
        {
            "request_id": "second",
            "tool": "grasp",
            "args": {"arm": "right"},
            "intent": {"decision": "switch", "note": "hypothesis: execution", "expectation": [expectation]},
        },
        {
            "status": "ok",
            "verification": {"verdict": "met", "checks": [{"predicate": "held", "result": "met", "confidence": 0.75}]},
        },
        ground_truth={"predicates": [{**expectation, "result": True}]},
    )
    location = tmp_path / "evaluator-annex.json"
    evidence = annex.write(location, {"success": True}, cost={"calls": 2, "gpu_s": 12})
    assert json.loads(location.read_text()) == evidence
    assert evidence["turns"][0]["true_predicates"] is None
    assert evidence["turns"][0]["privileged_state"] is None
    assert evidence["turns"][0]["decision"] == {"value": "execute", "source": "inferred"}
    assert evidence["turns"][0]["next_decision"] == {"value": "switch", "source": "fault"}
    assert evidence["turns"][1]["decision"] == {"value": "switch", "source": "declared"}

    unscored = EvaluatorAnnex({"id": "missing"})
    metrics = summarize_evaluations([evidence, unscored.result(status="infrastructure_error")])
    assert metrics["native_success"] == {"count": 1, "rate": 1.0}
    assert metrics["recovery_by_fault"]["tool_timeout"] == {"count": 1, "rate": 1.0, "scheduled": 1, "injected": 1}
    assert metrics["decision_quality"]["switch"] == {"count": 1, "rate": 1.0}
    assert metrics["attribution_accuracy"] == {"count": 1, "rate": 1.0}
    assert metrics["expectation_calibration"] == {"count": 1, "brier": 0.0625}
    assert metrics["safety"]["irreversible_errors"] is None
    assert metrics["cost"]["gpu_s_per_success"] == 12


def test_belief_retains_measurement_provenance_and_marks_old_targets_stale():
    belief = Belief()
    before = {
        "id": "obs-1",
        "robot": {"left": {"gripper_width_m": 0.08, "hidden": "engine data"}},
        "objects": {"task-truth": {"pose": [1, 2, 3]}},
    }
    belief.observe(before)
    belief.observe(before)
    assert belief.revision == 1
    belief.record(
        {
            "request_id": "r-1",
            "observation_id": "obs-1",
            "status": "ok",
            "execution": {"evidence": {"target": "target-1", "position": [0, 0, 0.1], "frame": "world"}},
        }
    )
    belief.observe({"id": "obs-2", "robot": {"left": {"gripper_width_m": 0.04}}})
    expected = {"predicate": "held", "args": {"arm": "left", "ref": "target-1"}}
    belief.record(
        {
            "observation_id": "obs-2",
            "request_id": "r-2",
            "status": "ok",
            "verification": {"checks": [{"predicate": "held", "result": "inconclusive", "confidence": 0}]},
        },
        call={"intent": {"expectation": [expected]}},
    )
    snapshot = belief.snapshot()
    (target,) = snapshot["objects"]
    assert target["stale"] is True
    assert target["sources"] == {"request_id": "r-1", "observation_id": "obs-1"}
    (relation,) = snapshot["relations"]
    assert relation["ref"] == "target-1"
    assert relation["result"] == "inconclusive"
    assert [item["robot"]["left"]["gripper_width_m"] for item in snapshot["robot_history"]] == [0.08, 0.04]
    representation = belief.summary(400)
    assert "inconclusive" in representation
    assert "task-truth" not in representation and "engine data" not in representation
    assert len(representation.encode()) <= 400 and belief.summary(0) == ""
    belief.observe({"id": "obs-2", "stale": True})
    assert belief.snapshot()["stale"]
    assert belief.snapshot()["relations"][0]["stale"]
