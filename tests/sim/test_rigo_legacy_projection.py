import numpy as np
import pytest

from alpha_agent.rigo.app.registry import open_registered_worker
from alpha_agent.rigo.eval.benchmarks import cases_for
from alpha_agent.rigo.learn.dataset import read_demonstrations, write_demonstration
from alpha_agent.rigo.runtime.legacy_loop import replay_demonstration, run_episode
from alpha_agent.rigo.runtime.legacy_projection import run_verified_relay
from alpha_agent.rigo.runtime.tools.definitions import resolve


@pytest.mark.sim_alphagym
def test_verified_relay_preserves_forced_miss_demonstration(legacy_alphagym, tmp_path):
    case_id = "relay-1005-left_to_right-forced_miss"
    case = next(case for case in cases_for("alphagym", "train", smoke=True) if case["id"] == case_id)
    options = {"max_calls": 64, "max_controls": 1600, "max_controls_per_call": 400, "seed": case["seed"]}
    with open_registered_worker("alphagym", legacy_alphagym) as worker:
        profile = resolve({"profile": "manipulation", "include": ["ee_move", "grasp", "place"]}, worker.capabilities)
        legacy = run_episode(worker, case, worker.oracle_act, profile=profile, **options)
        projected = run_verified_relay(worker, case, worker.oracle_act, profile=profile, **options)

        assert legacy["status"] == "completed"
        assert legacy["score"]["success"] and legacy["score"]["forced_miss"]
        assert any(turn["receipt"].get("reason") == "grasp_not_verified" for turn in legacy["history"])
        for key in ("case_id", "status", "score", "reason", "controls", "calls", "tool_profile_sha256"):
            assert projected[key] == legacy[key]
        for expected, actual in zip(legacy["history"], projected["history"], strict=True):
            assert actual["call"] == expected["call"]
            assert actual["tools"] == expected["tools"]
            np.testing.assert_equal(actual["receipt"], expected["receipt"])
            assert list(actual["receipt"]) == list(expected["receipt"])
            np.testing.assert_equal(actual["observation"], expected["observation"])

        legacy_root, projected_root = tmp_path / "legacy", tmp_path / "projected"
        write_demonstration(legacy_root, case_id, legacy["history"])
        write_demonstration(projected_root, case_id, projected["history"])
        _, legacy_digest, _ = read_demonstrations(legacy_root)
        exported_episodes, projected_digest, _ = read_demonstrations(projected_root)
        assert legacy_digest == projected_digest
        exported = {**projected, "history": exported_episodes[0]}
        replay = replay_demonstration(worker, case, exported, profile=profile, **options)

    assert replay == {
        "verified": True,
        "calls": legacy["calls"],
        "controls": legacy["controls"],
        "success": True,
        "reason": legacy["reason"],
    }
