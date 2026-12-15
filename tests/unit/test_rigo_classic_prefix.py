"""An observed native policy prefix only proves execution, independently of task scoring."""

from copy import deepcopy

import pytest

from alpha_agent.rigo.backends.libero import AlphaGymLibero
from alpha_agent.rigo.contracts import Predicate, ToolIntent
from alpha_agent.rigo.runtime.verify.post import evaluate_predicate, post_verify


PREFIX = Predicate("policy_prefix", {"request_id": "r1", "observation_id": "obs-0", "max_controls": 5})
BEFORE = {"id": "obs-0"}
AFTER = {"id": "obs-1", "robot": {"arm": {"ee_pose_wxyz": [0.2, 0.1, 1.14, 1, 0, 0, 0], "gripper_width_m": 0.07}}}
REPORT = {
    "controls": 5,
    "stop": "completed",
    "evidence": {
        "request_id": "r1",
        "observation_id": "obs-0",
        "episode_id": "e",
        "skill_call_id": "s",
        "control_step": 0,
        "control_step_after": 5,
        "prediction_controls": 10,
        "executed_controls": 5,
    },
}


def test_prefix_is_only_available_for_host_execution():
    with pytest.raises(ValueError, match="verified executor"):
        ToolIntent("execute", (PREFIX,))
    assert evaluate_predicate(PREFIX, AFTER).result == "inconclusive"
    assert post_verify([PREFIX], BEFORE, AFTER, REPORT).verdict == "met"
    assert post_verify([PREFIX.to_dict()], BEFORE, AFTER, REPORT).verdict == "met"
    assert post_verify([PREFIX], BEFORE, BEFORE, REPORT).verdict == "inconclusive"
    assert post_verify([PREFIX], BEFORE, {**AFTER, "stale": True}, REPORT).verdict == "inconclusive"


@pytest.mark.parametrize(
    "changed,verdict",
    [
        ({"control_step_after": 6}, "violated"),
        ({"prediction_controls": 11}, "violated"),
        ({"executed_controls": 4}, "violated"),
        ({"request_id": "r0"}, "inconclusive"),
        ({"observation_id": "obs-2"}, "inconclusive"),
    ],
)
def test_prefix_rejects_cross_request_and_partial_receipts(changed, verdict):
    receipt = deepcopy(REPORT)
    receipt["evidence"].update(changed)
    assert post_verify([PREFIX], BEFORE, AFTER, receipt).verdict == verdict


def test_classic_bridge_rejects_mismatched_case_before_opening_simulator():
    def factory(*args, **kwargs):
        pytest.fail("simulator should not be opened")

    backend = AlphaGymLibero(factory, {}, {"env_task": "libero_spatial/0"})
    case = {"task_id": 0, "initial_state_index": 0, "seed": 0}
    with pytest.raises(ValueError, match="task differs"):
        backend.reset({**case, "task_id": 1})
    with pytest.raises(ValueError, match="same native suite"):
        backend.reset({**case, "suite": "libero_goal"})
    with pytest.raises(ValueError, match="consistent saved instance"):
        backend.reset({**case, "instance": 1})
