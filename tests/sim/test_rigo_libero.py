from itertools import count
from time import monotonic

import numpy as np
import pytest

from alpha_agent.rigo.app.registry import open_registered_worker as open_worker
from alpha_agent.rigo.runtime.legacy_session import EpisodeSession
from alpha_agent.rigo.backends.libero import CAMERAS, LIBERO_REVISION
from alpha_agent.rigo.eval.libero_smoke import OBJECT_SMOKE_CASE, OBJECT_SMOKE_IMAGE_SIZE, object_smoke_actions


pytestmark = pytest.mark.sim_libero


def test_native_libero_reset_calibration_and_bounded_action(libero_worker_config):
    case = {
        "id": "libero-spatial-0-init0",
        "suite": "libero_spatial",
        "task_id": 0,
        "initial_state_index": 0,
        "seed": 0,
    }
    with open_worker("libero", {**libero_worker_config, "image_size": 96}) as adapter:
        session = EpisodeSession(adapter, case, max_controls=4, max_controls_per_call=4)
        assert adapter.identity["commit"] == LIBERO_REVISION
        assert set(adapter.capabilities) == {"ee_move", "gripper_set"}

        observed = session.observation
        assert set(observed) == {"id", "instruction", "proprio", "cameras"}
        assert "black bowl" in observed["instruction"].lower()
        assert np.isfinite(observed["proprio"]).all()
        assert tuple(observed["cameras"]) == CAMERAS
        for view in observed["cameras"].values():
            assert view["rgb"].shape == (96, 96, 3) and view["rgb"].dtype == np.uint8
            assert np.ptp(view["rgb"]) > 0
            assert view["depth"].shape == (96, 96) and (view["depth"] > 0).all()
            assert view["intrinsics"].shape == (3, 3) and view["camera_to_world"].shape == (4, 4)

        projected = session.dispatch(
            {
                "id": "project",
                "tool": "project_target",
                "args": {"camera": "agentview", "pixel": [48, 48]},
            }
        )
        assert projected["status"] == "ok" and projected["controls"] == 0
        assert projected["observation_id"] == observed["id"] and projected["evidence"]["frame"] == "world"
        assert np.isfinite(projected["evidence"]["position"]).all()
        denied = session.dispatch({"id": "width", "tool": "gripper_set", "args": {"arm": "arm", "width_m": 0.03}})
        assert denied["reason"] == "unsupported_gripper_width" and denied["controls"] == 0

        motion = {"arm": "arm", "mode": "delta", "position": [0.08, 0.0, 0.01]}
        plan = adapter.plan_motion("ee_move", motion)
        assert plan["feasible"] is True and plan["native_collision_guard"] is False
        blocked = adapter.execute_bounded(
            "ee_move",
            motion,
            max_controls=4,
            envelope={"max_controls": 4},
            lease={"expires_monotonic": monotonic() - 1.0},
        )
        assert blocked == {"status": "failed", "controls": 0, "reason": "motion_lease_expired"}
        moved = session.dispatch({"id": "move", "tool": "ee_move", "args": motion})
        assert moved["controls"] == 4 and moved["evidence"]["frame"] == "world"
        assert moved["observation_id"] != observed["id"]
        assert np.linalg.norm(session.observation["proprio"][:3] - observed["proprio"][:3]) > 0.01
        result = session.result()
        assert result["score"] == adapter.score()
        assert result["score"]["control_steps"] == result["controls"] == 4
        assert result["score"]["success"] is False


def test_native_libero_object_script_reaches_benchmark_success(libero_worker_config):
    from alpha_agent.rigo.runtime.session import EpisodeSession as VerifiedEpisode

    with open_worker("libero", {**libero_worker_config, "image_size": OBJECT_SMOKE_IMAGE_SIZE}) as adapter:
        session = VerifiedEpisode(adapter, OBJECT_SMOKE_CASE, max_controls=280, max_controls_per_call=75)
        actions, receipt = object_smoke_actions(), None
        for ordinal in count():
            try:
                action = actions.send(receipt)
            except StopIteration:
                break
            if session.finished:
                break
            receipt = session.dispatch(
                {**action, "request_id": f"step-{ordinal}", "observation_id": session.observation["id"]}
            )
        result = session.finish()
        assert result["score"] == adapter.score()
        assert result["score"]["success"] is True and result["score"]["terminated"] is True
        assert 0 < result["controls"] == result["score"]["control_steps"] < 280
