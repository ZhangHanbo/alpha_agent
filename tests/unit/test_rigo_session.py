from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from alpha_agent.rigo.runtime.legacy_loop import replay_demonstration, run_episode
from alpha_agent.rigo.runtime.verify.workspace import SafetyPolicy
from alpha_agent.rigo.runtime.legacy_session import EpisodeSession

from tests.fakes import FakeBackend


def fixture_backend(*, interrupted_at=None, terminates=False):
    backend = FakeBackend(
        capabilities={"ee_move", "grasp"},
        outcomes=[{"controls": 8}] * 5,
        success_after=1 if terminates else None,
    )
    camera = {
        "rgb": np.zeros((2, 2, 3), np.uint8),
        "depth": np.ones((2, 2)),
        "intrinsics": np.eye(3),
        "camera_to_world": np.eye(4),
    }

    def observe():
        if backend.controls and interrupted_at == "observe":
            raise TimeoutError("Observation missing after motion")
        return {
            "instruction": "Move the block.",
            "proprio": [backend.controls],
            "robot": {"left": {"ee_pose_wxyz": [0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]}},
            "cameras": {"front": camera},
        }

    def interrupted(_step):
        raise TimeoutError("No terminal response")

    backend.observe = observe
    if interrupted_at == "execute":
        backend.on_tick = interrupted
    return backend


def move(request_id, position=(0.2, 0.0, 0.3), **options):
    return {"id": request_id, "tool": "ee_move", "args": {"arm": "left", "position": list(position), **options}}


CASE = {"id": "relay"}
WORKSPACE = {"frame": "world", "lower_m": [-0.5, -0.5, -0.02], "upper_m": [0.5, 0.5, 0.7]}


def test_dispatch_is_serial_and_retries_keep_original_receipt_and_observation():
    adapter = fixture_backend()
    session = EpisodeSession(adapter, CASE, max_calls=2, max_controls_per_call=1)
    first = session.observation["id"]
    proposals = [move("first"), move("second")]

    with ThreadPoolExecutor(max_workers=2) as executor:
        receipts = list(executor.map(lambda proposal: session.dispatch(proposal, observation_id=first), proposals))
    assert {receipt["status"] for receipt in receipts} == {"ok", "rejected"}
    succeeded = next(index for index, receipt in enumerate(receipts) if receipt["status"] == "ok")
    assert receipts[1 - succeeded]["reason"] == "stale_observation"
    assert session.reason == "call_budget"
    assert session.observation["id"] != first
    assert session.dispatch(proposals[succeeded], observation_id=first) == receipts[succeeded]
    request_id = proposals[succeeded]["id"]
    assert session.dispatch(move(request_id, (0.1, 0, 0.3)), observation_id=first)["reason"] == "request_id_conflict"
    assert session.dispatch(move("new"))["reason"] == "episode_finished"
    assert session.result()["calls"] == 2
    assert adapter.controls == 1


def test_native_completion_and_both_control_budgets_apply_before_next_turn():
    adapter = fixture_backend(terminates=True)
    session = EpisodeSession(adapter, CASE, max_calls=1, max_controls=2, max_controls_per_call=5)
    assert session.dispatch(move("first"))["controls"] == 2
    assert session.finish("client_eof")["reason"] == "native_boundary"
    assert session.result()["score"]["success"] is True
    assert session.dispatch(move("new"))["reason"] == "episode_finished"


def test_safety_admits_verified_delta_and_blocks_unsafe_targets_despite_shadow_risk():
    def predictor(name, args, observation):
        args["position"] = [8.0, 8.0, 8.0]
        observation["proprio"][0] = 99
        return 0.99

    adapter = fixture_backend()
    safety = SafetyPolicy({"workspace": WORKSPACE}, predictor=predictor)
    session = EpisodeSession(adapter, CASE, max_controls_per_call=1, safety=safety)
    initial = session.observation
    assert "robot" not in initial
    denied = session.dispatch(move("outside", (0.4, 0, 0), mode="delta"), observation_id=initial["id"])
    assert denied == {
        "status": "rejected",
        "controls": 0,
        "observation_id": initial["id"],
        "reason": "outside_workspace",
        "safety": {"decision": "deny", "reason": "outside_workspace", "shadow": {"status": "ok", "risk": 0.99}},
    }
    assert session.observation is initial
    assert not adapter.commands
    allowed = session.dispatch(move("inside", (0.1, 0, 0), mode="delta"), observation_id=initial["id"])
    assert allowed["status"] == "ok"
    assert allowed["safety"]["decision"] == "allow"
    assert adapter.commands[0][1]["position"] == [0.1, 0, 0]
    assert initial["proprio"].tolist() == [0]


def test_safety_blocks_grounded_targets_and_preserves_read_only_tools():
    adapter = fixture_backend()
    session = EpisodeSession(adapter, CASE, safety={"workspace": WORKSPACE})
    projection = session.dispatch(
        {"id": "ground", "tool": "project_target", "args": {"camera": "front", "pixel": [1, 0]}}
    )
    assert projection["status"] == "ok"
    grasp = {"id": "grasp", "tool": "grasp", "args": {"arm": "left", "target": projection["evidence"]["target"]}}
    assert session.dispatch(grasp)["reason"] == "outside_workspace"
    assert not adapter.commands

    read_only = EpisodeSession(adapter, CASE, safety={"motion_enabled": False})
    assert read_only.dispatch(move("first"))["reason"] == "motion_disabled"
    assert read_only.dispatch({"id": "view", "tool": "focus_view", "args": {"camera": "front"}})["status"] == "ok"
    assert not adapter.commands


def test_versioned_workspace_shadow_risk_is_bounded_and_advisory():
    config = {"version": 1, "workspace": WORKSPACE, "shadow_predictor": "workspace_margin"}
    for invalid in (2, True, "1"):
        with pytest.raises(ValueError, match="version 1"):
            SafetyPolicy({**config, "version": invalid})
    with pytest.raises(ValueError, match="requires a workspace"):
        SafetyPolicy({"shadow_predictor": "workspace_margin"})
    with pytest.raises(ValueError, match="one shadow predictor"):
        SafetyPolicy(config, predictor=lambda *_: 1.0)

    adapter = fixture_backend()
    session = EpisodeSession(adapter, CASE, max_controls_per_call=1, safety=config)
    receipts = [session.dispatch(move(str(x), (x, 0, 0.34))) for x in (0, 0.4, 0.5, 0.6)]
    risks = [receipt["safety"]["shadow"]["risk"] for receipt in receipts]
    assert risks == pytest.approx([0.0, 0.8, 1.0, 1.0])
    assert [receipt["status"] for receipt in receipts] == ["ok", "ok", "ok", "rejected"]
    assert adapter.controls == 3


@pytest.mark.parametrize(("interrupted_at", "known_controls"), [("execute", 0), ("observe", 1)])
def test_uncertain_motion_is_terminal_and_retained_without_motion_replay(interrupted_at, known_controls):
    adapter = fixture_backend(interrupted_at=interrupted_at)
    session = EpisodeSession(adapter, CASE, max_controls_per_call=1)
    observation_id = session.observation["id"]
    attempt = move("first")
    receipt = session.dispatch(attempt, observation_id=observation_id)
    assert receipt == {
        "status": "interrupted",
        "controls": known_controls,
        "reason": "execution_outcome_unknown",
        "observation_id": observation_id,
    }
    assert session.observation["stale"] is True
    assert session.dispatch(attempt, observation_id=observation_id) == receipt
    assert session.dispatch(move("new"))["reason"] == "episode_finished"
    result = session.finish("client_eof")
    assert result["status"] == "infrastructure_error"
    assert result["history"][0]["receipt"] == receipt
    assert result["error"].startswith("TimeoutError:")
    assert not replay_demonstration(adapter, CASE, result)["verified"]
    assert adapter.reset_count == adapter.controls == 1


def test_local_episode_uses_the_same_safety_gate_and_retains_samples():
    adapter = fixture_backend()

    def policy(observation, tools, history):
        if history:
            assert history[-1]["receipt"]["safety"]["decision"] == "deny"
            return None, {"tokens": [2]}
        return move("outside", (0, 0, 1)), {"tokens": [1]}

    outcome = run_episode(adapter, CASE, policy, safety={"workspace": WORKSPACE})
    assert outcome["reason"] == "policy_stop"
    assert [turn["sample"]["tokens"] for turn in outcome["history"]] == [[1], [2]]
    assert adapter.controls == 0
