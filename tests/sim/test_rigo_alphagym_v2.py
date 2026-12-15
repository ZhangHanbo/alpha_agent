"""Qualification cases for the pinned AlphaGym Runtime V2 worker."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import pytest

from alpha_agent.rigo.eval.benchmarks import cases_for
from alpha_agent.rigo.app.registry import open_registered_worker as open_worker
from alpha_agent.rigo.runtime.drive import ActorDriver, run_driver
from alpha_agent.rigo.runtime.session import EpisodeSession


PROFILE = {"profile": "manipulation", "disable_providers": ["sam3"]}
SMOKE = cases_for("alphagym", "development", smoke=True)


pytestmark = pytest.mark.sim_alphagym_v2


@pytest.mark.parametrize("case", SMOKE, ids=[case["id"] for case in SMOKE])
def test_relay_native_success(alphagym_v2, case):
    with open_worker("alphagym_v2", alphagym_v2) as backend:
        session = EpisodeSession(backend, case, profile=PROFILE)
        result = run_driver(session, ActorDriver(backend.oracle_act), seed=case["seed"])
    assert result["score"]["success"]
    assert result["controls"] == result["score"]["control_steps"]
    assert all(turn["decision_source"] == "declared" for turn in result["history"])
    if case["condition"] == "forced_miss":
        assert result["score"]["forced_miss"]
        assert any(turn["decision"] == "gather" for turn in result["history"])


def test_control_tick_stop_keeps_known_count(alphagym_v2, tmp_path):
    recording = {"directory": str(tmp_path), "level": "turns", "fps": 10}
    with open_worker("alphagym_v2", alphagym_v2, recording=recording) as backend:
        session = EpisodeSession(backend, SMOKE[0], profile=PROFILE)
        context = session.context()
        call = {
            "request_id": "motion",
            "observation_id": context["observation"]["id"],
            "tool": "ee_move",
            "args": {"arm": "right", "position": [0.46, -0.04, 0.39]},
        }
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(session.dispatch, call)
            until = monotonic() + 5
            while not backend.clock.get("sim_step") and not pending.done() and monotonic() < until:
                sleep(0.002)
            assert backend.clock.get("sim_step", 0) > 0
            last_seen = backend.clock["sim_step"]
            assert backend.request_stop()
            receipt = pending.result(timeout=5)
        assert receipt["status"] == "aborted"
        assert receipt["execution"]["stop"] == "operator_stop"
        assert receipt["execution"]["controls"] == backend.score()["control_steps"]
        assert 0 <= receipt["execution"]["controls"] - last_seen // 12 <= 4


def test_composition_native_score_matches_python_and_mcp(alphagym_v2):
    from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge

    config = {**alphagym_v2, "task": "composition"}
    case = {"id": "composition-parity", "task_id": "validation_04", "seed": 0}
    with open_worker("alphagym_v2", config) as backend:
        python = EpisodeSession(backend, case, profile=PROFILE, max_controls=7500)
        expected = run_driver(python, ActorDriver(backend.oracle_act), seed=case["seed"])
    with open_worker("alphagym_v2", config) as backend:
        session = EpisodeSession(backend, case, profile=PROFILE, max_controls=7500)
        bridge = RigoBridge(session)
        observation = bridge.call("observe", {}).structuredContent["observation"]
        assert "program" not in observation and "split" not in observation
        for turn in expected["history"]:
            call = dict(turn["call"])
            name = call.pop("tool")
            replay = bridge.call(name, call).structuredContent["receipt"]
            expected_receipt = turn["receipt"]
            assert replay["status"] == expected_receipt["status"]
            assert replay["execution"]["controls"] == expected_receipt["execution"]["controls"]
            assert replay["verification"] == expected_receipt["verification"]
        replay_result = session.finish()
    assert replay_result["score"] == expected["score"]
    assert replay_result["score"]["success"]
