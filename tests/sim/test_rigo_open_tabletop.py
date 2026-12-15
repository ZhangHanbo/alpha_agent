"""Qualify the task-free table through the existing supervisor and episode recorder."""

import json
from pathlib import Path

import numpy as np
import pytest

from alpha_agent.rigo.app.episodes import hosted_episode
from alpha_agent.rigo.app.registry import open_backend
from alpha_agent.rigo.backends.alphagym.common import OVERHEAD, SAFE_POSITION, project_pixel
from alpha_agent.rigo.contracts.open_task import OPEN_TABLETOP_PROFILE, make_open_case
from alpha_agent.rigo.recording import validate_bundle


pytestmark = pytest.mark.sim_alphagym_v2


def _config(alphagym_v2):
    profiles = Path(__file__).resolve().parents[2] / "alpha_agent/rigo/configs"
    config = json.loads((profiles / f"{OPEN_TABLETOP_PROFILE}.json").read_text(encoding="utf-8"))
    config["simulator"].update(alphagym_v2)
    config["runtime"]["mode"] = "supervised"
    return {**config, "recording": "turns"}


def _call(session, tool, args, expectation):
    receipt = session.dispatch(
        {
            "request_id": f"open-{tool}",
            "observation_id": session.observation["id"],
            "tool": tool,
            "args": args,
            "intent": {"decision": "execute", "expectation": [expectation]},
        }
    )
    assert receipt["status"] == "ok", receipt
    assert receipt["verification"]["verdict"] == "met", receipt


def _target(session, point):
    camera = session.observation["cameras"][OVERHEAD]
    pixel = np.rint(project_pixel(camera, point)).astype(int).tolist()
    return {"camera": OVERHEAD, "pixel": pixel}


def test_open_tabletop_places_blue_block_with_a_verified_unscored_result(alphagym_v2, tmp_path):
    config = _config(alphagym_v2)
    case = make_open_case("Move the front-left blue block to the left target zone.")
    directory = tmp_path / "episode"
    with hosted_episode(config, case, directory, driver="manual", approver=lambda *_: True) as episode:
        session = episode.session
        assert session.observation["instruction"] == case["instruction"]
        assert not episode.adapter.backend_features.oracle
        assert not episode.adapter.backend_features.faults
        assert not episode.adapter.backend_features.truth
        park = SAFE_POSITION["right"]
        _call(
            session,
            "ee_move",
            {"arm": "right", "position": park},
            {"predicate": "ee_at", "args": {"arm": "right", "pose": park, "tol": 0.02}},
        )
        _call(
            session,
            "grasp",
            {"arm": "left", "target": _target(session, [-0.425, 0.138, 0.044])},
            {"predicate": "in_contact", "args": {"arm": "left"}},
        )
        _call(
            session,
            "place",
            {"arm": "left", "target": _target(session, [-0.42, -0.34, 0.0])},
            {"predicate": "released", "args": {"arm": "left"}},
        )
        assert not session.finished
        assert session.history[-1]["receipt"]["execution"]["evidence"]["release_verified"]
        result = episode.finish("operator_finish")
    assert result["score"]["scored"] is False
    assert result["score"]["success"] is False
    assert result["score"]["safety_violation"] is False
    assert result["reason"] == "operator_finish"
    assert all(turn["observation"]["instruction"] == case["instruction"] for turn in result["history"])
    assert all(turn["true_predicates"] is None for turn in result["evaluator_annex"]["turns"])
    assert validate_bundle(directory) == {"valid": True, "complete": True, "errors": []}


def test_open_tabletop_different_instructions_share_deterministic_reset(alphagym_v2):
    with open_backend(_config(alphagym_v2)) as worker:
        first = worker.reset(make_open_case("Move the blue block."))
        identity = worker.case_identity
        second = worker.reset(make_open_case("Move the red block."))
        assert second["instruction"] == "Move the red block."
        assert first["instruction"] != second["instruction"]
        assert identity["scene_sha256"] == worker.case_identity["scene_sha256"]
        assert identity["instruction_sha256"] != worker.case_identity["instruction_sha256"]
        assert worker.score()["control_steps"] == 0
        np.testing.assert_array_equal(first["cameras"][OVERHEAD]["rgb"], second["cameras"][OVERHEAD]["rgb"])
