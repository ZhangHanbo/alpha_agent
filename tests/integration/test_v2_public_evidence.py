"""The v2 model and tool channels keep execution evidence separate from the private judge."""

from collections import UserDict
import json
from types import MappingProxyType

import numpy as np

from alpha_agent.rigo.evaluation import run_experiment
from alpha_agent.rigo.evaluation.model import public_feedback
from alpha_agent.rigo.evaluation.protocol import public
from alpha_agent.rigo.recording.bundle import PRIVATE_FIELDS
from alpha_agent_sdk import HarnessSpec
from tests.integration.test_v2_evaluation_adapters import Backend, ports


HIDDEN = {
    key: "private-sentinel"
    for key in PRIVATE_FIELDS
    | {
        "private_state",
        "symbolic_goals",
        "true_predicates",
        "operator_verification",
        "operator_goal_success",
        "verification_truth",
        "task_success",
        "reward",
        "score",
        "native_score",
        "termination_reason",
        "path",
        "files",
        "videos",
    }
}
VERIFIED = {"verdict": "met", "effect_id": "move-target", "evidence": {"position": [1, 2, 3]}}


def test_public_projection_keeps_images_and_receipts_in_nested_mapping_types():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    receipt = UserDict({"status": "ok", "verification": MappingProxyType({**HIDDEN, **VERIFIED})})
    raw = MappingProxyType({"rgb": rgb, "receipts": (receipt,), **HIDDEN})
    view = public(raw)
    assert set(view) == {"rgb", "receipts"} and view["rgb"] is rgb
    assert view["receipts"] == [{"status": "ok", "verification": VERIFIED}]
    assert json.loads(public_feedback(raw))["receipts"] == view["receipts"]
    assert receipt["verification"]["private_state"] == "private-sentinel"


class _PrivateScene(Backend):
    def observe(self):
        view = super().observe()
        view["observation"].update(HIDDEN)
        return view

    def call(self, name, args, *, observation_id):
        result = super().call(name, args, observation_id=observation_id)
        result["receipt"].update(verification={**VERIFIED, **HIDDEN}, data={"distance": 1, **HIDDEN})
        return result

    def run_policy(self, artifact, *, on_start):
        result = super().run_policy(artifact, on_start=on_start)
        return {**result, "result": [{"verification": VERIFIED, **HIDDEN}]}

    def score(self):
        return {"task_success": self.success, "operator_goal_success": False, "private_state": "judge-only"}


def test_capx_program_feedback_is_filtered_before_json_enters_the_model_prompt():
    history = []
    bindings = {**ports("capx", ["move(0)", "FINISH"], history), "backend_factory": _PrivateScene}
    report = run_experiment({"cases": [{"seed": 1}], "revision_limits": [2]}, **bindings)
    (row,) = report["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert len(history) == 2 and "move-target" in history[-1]
    assert all("private-sentinel" not in message for message in history)
    assert row["native_score"]["private_state"] == "judge-only"
    assert row["operator_goal_success"] is False


def test_direct_calls_and_hosted_steps_keep_public_receipt_evidence():
    class Harness:
        def describe(self):
            return HarnessSpec("check-receipts", "1", supports_debugging=True)

        def run_episode(self, episode, model, tools, **_):
            view = episode.observe()
            direct = episode.call("move", {}, observation_id=view["observation"]["id"])
            skill = episode.run_policy({"skill_program": [{"tool": "move", "args": {}}]})
            assert "private-sentinel" not in json.dumps([view, direct, skill])
            assert skill["program_ok"] and skill["last_receipt"] == skill["receipts"][0]
            for receipt in (direct["receipt"], skill["last_receipt"]):
                assert receipt["verification"] == VERIFIED
                assert receipt["data"] == {"distance": 1}
            return {}

    bindings = {**ports("cap"), "backend_factory": _PrivateScene, "harness_factory": Harness}
    report = run_experiment({"cases": [{"seed": 1}], "revision_limits": [1]}, **bindings)
    (row,) = report["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["calls"] == 2 and row["revisions"] == 1
    assert row["trials"][0]["programs"][0]["receipts"][0]["verification"] == VERIFIED
