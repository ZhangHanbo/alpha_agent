"""Require the pinned native Classic interpreter and a local Alpha Gym checkout."""

import os
from pathlib import Path
import subprocess

import pytest

from alpha_agent.rigo.app.registry import open_backend
from alpha_agent.rigo.backends.libero import LIBERO_REVISION
from alpha_agent.rigo.runtime.session import EpisodeSession


@pytest.mark.sim_libero
def test_classic_libero_single_owner_and_duplicate_request(libero_worker_config):
    root = Path(os.getenv("RIGO_SIM_ALPHAGYM_ROOT", Path(__file__).resolve().parents[3] / "alpha_gym"))
    if not (root / "alpha_gym/envs/_libero.py").exists():
        pytest.skip("Set RIGO_SIM_ALPHAGYM_ROOT to an Alpha Gym checkout with Classic LIBERO")
    options = {k: v for k, v in libero_worker_config.items() if k != "runtime_python"}
    config = {
        "backend": "alphagym",
        "simulator": {
            "env_id": "libero_classic",
            "env_task": "libero_spatial/0",
            "runtime_python": libero_worker_config["runtime_python"],
            "source_root": str(root),
            "allow_dirty": True,
            "source_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
            "env_options": {**options, "image_size": 96},
        },
    }
    case = {"id": "classic", "suite": "libero_spatial", "task_id": 0, "initial_state_index": 0, "seed": 0}
    with open_backend(config) as backend:
        session = EpisodeSession(backend, case, max_controls=12, max_controls_per_call=4)
        assert backend.case_identity["commit"] == LIBERO_REVISION
        assert backend.case_identity["action_contract"] == "libero.normalized_delta7/v1"
        assert backend.case_identity["settle_steps"] == 10
        assert backend.case_identity["instance"] == backend.score()["control_steps"] == 0
        assert "black bowl" in session.observation["instruction"].lower()
        call = {
            "request_id": "one",
            "observation_id": session.observation["id"],
            "tool": "ee_move",
            "args": {"arm": "arm", "mode": "delta", "position": [0.04, 0, 0]},
        }
        receipt = session.dispatch(call)
        assert receipt["execution"]["controls"] == 4
        session.dispatch(call)
        assert backend.score() == {"control_steps": 4, "success": False, "terminated": False, "truncated": False}
