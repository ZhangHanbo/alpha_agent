"""End-to-end transport and replay bindings. No hardware, checkpoints or GPU."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from alpha_agent_sdk import ContractError, LearnedPolicyPort, PolicyError, policies

ROOT = Path(__file__).resolve().parents[2]


def _observation():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    return {"image": image, "wrist_image": image, "state": np.zeros(8, dtype=np.float32), "prompt": "open"}


def test_incomplete_pins_prevent_even_a_handshake():
    with pytest.raises(ContractError, match="checkpoint"):
        policies.connect(endpoint="ws://127.0.0.1:8766", metadata={})


@pytest.mark.policy_wire
def test_real_hive_request_is_pinned_and_bounded(tmp_path):
    pytest.importorskip("hive.serving")
    path = tmp_path / "meta.json"
    with policies.diagnostic_server(metadata=path) as server:
        metadata = json.loads(path.read_text())
        with pytest.raises(ValueError, match="loopback"):
            policies.connect(endpoint="ws://outside.invalid:8766", metadata=path)
        invalid = {**metadata, "checkpoint_sha256": "a" * 64}
        with pytest.raises(ContractError, match="does not match"):
            policies.connect(endpoint=server.endpoint, metadata=invalid).describe()
        for fields in ({"diagnostic": False}, {"predict_horizon": 11}, {"execute_horizon": 6}):
            with pytest.raises(ContractError):
                policies.connect(endpoint=server.endpoint, metadata={**metadata, **fields})
        with policies.connect(endpoint=server.endpoint, metadata=path) as policy:
            assert isinstance(policy, LearnedPolicyPort)
            assert policy.describe().diagnostic
            obs = _observation()
            with pytest.raises(PolicyError):
                policy.infer(obs, control_step=0)
            policy.open("e1", "skill")
            with pytest.raises(PolicyError):
                policy.open("e2", "other")
            with pytest.raises(ValueError, match="state"):
                policy.infer({**obs, "state": np.zeros(7)}, control_step=0)
            with pytest.raises(ContractError, match="episode_id"):
                policy.infer(obs, episode_id="stale", control_step=0)
            with pytest.raises(ContractError, match="skill_call_id"):
                policy.infer(obs, skill_call_id="wrong", control_step=0)
            with pytest.raises(ContractError, match="different policy request"):
                policy.infer({**obs, "observation_id": "stale"}, observation_id="new", control_step=0)
            actions = policy.infer(obs, episode_id="e1", skill_call_id="skill", control_step=0).actions
            assert actions.shape == (10, 7)
            assert (actions[:, 6] == -1).all() and (actions[:, :6] == 0).all()
            np.testing.assert_array_equal(policy.infer(deepcopy(obs), control_step=0).actions, actions)
            policy.cancel()
            with pytest.raises(PolicyError):
                policy.infer(obs, control_step=1)
            policy.open("e2", "other")
            assert policy.infer(obs, control_step=0).actions.shape == (10, 7)


@pytest.mark.policy_wire
def test_diagnostic_works_as_a_fresh_process():
    pytest.importorskip("hive.serving")
    test = subprocess.run(
        [sys.executable, ROOT / "examples/policies/diagnostic.py"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert json.loads(test.stdout)["executed_controls"] == 0


@pytest.mark.policy_wire
def test_replay_uses_original_hive_checks_for_each_adapter():
    pytest.importorskip("hive.learned_adapters")
    with pytest.raises(ContractError, match="No replay"):
        policies.replay("nmx_vla", {})
    grasp = policies.replay("contactdiffusion.fetch", {"pred_grasps_cam": [], "scores": [], "contact_pts": []})
    grasp.open("test", "grasp")
    assert grasp.describe().availability == "replay_only"
    points = np.zeros((1, 3))
    assert (
        grasp.infer({"full_pc": points, "segment_pc": points, "base_from_camera": np.eye(4)}, control_step=0).status
        == "no_candidate"
    )
    grasp.close()
    pose = policies.replay("umi_field", {"target_p": [0] * 3, "target_quat": [0, 0, 0, 1]})
    pose.open("test", "pose")
    rgb = np.zeros((224, 224, 3), np.uint8)
    data = {"rgb": rgb, "tcp_p": [0] * 3, "tcp_quat": [0, 0, 0, 1], "obj_pose": [0] * 3, "goal": [0] * 3}
    assert pose.infer(data, control_step=0).frame == "world"
    pose.cancel()
    actions = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.5] * 2, (16, 1))
    nmx = policies.replay("pi05_umi_dual_full_nmx", {"actions": actions})
    nmx.open("test", "action")
    observation = {**dict.fromkeys(nmx.describe().observations, rgb), "prompt": "place"}
    assert nmx.infer(observation, control_step=0).actions.shape == (16, 20)
    nmx.close()
