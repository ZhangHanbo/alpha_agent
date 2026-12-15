from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.app.registry import backend_module
from alpha_agent.rigo.backends.alphagym_env import AlphaGymEnvBackend
from alpha_agent.rigo.core.errors import ControlAbort
from alpha_agent.rigo.eval.protocol import reset_provenance


class FakeEnv:
    default_camera = None

    def __init__(self):
        self.steps = 0
        self.action_spec = SimpleNamespace(
            contract="test.native.v1", shape=(2,), low=np.full(2, -1.0), high=np.ones(2), prepare=self.prepare
        )

    @staticmethod
    def prepare(value):
        action = np.asarray(value)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid test action")
        return action

    def reset(self, *, seed):
        return self.observation(), {"success": None, "reset_sha256": str(seed), "physics_step": 120, "sim_time": 0.0}

    def observation(self):
        return {
            "instruction": "test",
            "proprioception": {"base": [0], "right": {"qpos": [self.steps]}},
            "cameras": {
                "head": {
                    "rgb": np.zeros((1, 2, 3), dtype=np.uint8),
                    "depth": np.ones((1, 2)),
                    "depth_valid": [[True, False]],
                    "intrinsics": np.eye(3),
                    "extrinsics": np.eye(4),
                    "frame": "base",
                }
            },
        }

    def step(self, action):
        self.steps += 1
        return self.observation(), 0.0, True, False, {"success": True, "physics_step": 132, "sim_time": 0.05}

    def close(self):
        pass


def test_frozen_instruction_does_not_change_observed_reset_witness():
    backend = AlphaGymEnvBackend(lambda *_args, **_kwargs: FakeEnv(), "libero_pro", "spatial/0", {}, {})
    original = backend.reset({"seed": 0})
    identity = reset_provenance(backend.case_identity)
    selected = backend.reset({"seed": 0, "instruction": "Frozen alternative wording."})
    assert original["instruction"] == "test" and selected["instruction"] == "Frozen alternative wording."
    assert identity["realized_reset_evidence"] == "observed_reset_sha256"
    assert reset_provenance(backend.case_identity) == identity


def test_bridge_routes_one_guarded_native_tick_and_keeps_native_score():
    assert backend_module({"backend": "alphagym", "simulator": {"env_id": "robocasa365"}}).endswith(".alphagym_env")
    native = FakeEnv()

    def make(env_id, *, task, split):
        assert (env_id, task, split) == ("robocasa365", "OpenDrawer", "pretrain")
        return native

    backend = AlphaGymEnvBackend(make, "robocasa365", None, {}, {})
    observation = backend.reset({"task_id": "OpenDrawer", "native_split": "pretrain", "seed": 3})
    assert observation["proprio"].tolist() == [0, 0]
    assert observation["cameras"]["head"]["frame"] == "base"
    assert np.isnan(observation["cameras"]["head"]["depth"][0, 1])
    assert backend.score()["scored"] is False
    assert backend.case_identity["reset_sha256"] == "3"

    def execute(action, expiry=None, **lease):
        return backend.execute_bounded(
            "native_step",
            {"action": action},
            max_controls=8,
            envelope={"max_controls": 8},
            lease={"expires_monotonic": monotonic() + 30 if expiry is None else expiry, **lease},
        )

    assert execute([0])["reason"] == "invalid_native_action"
    assert execute([2, 0])["reason"] == "native_action_outside_bounds"
    assert execute([0, 0], expiry=monotonic())["reason"] == "motion_lease_expired"
    assert execute([0, 0], workspace={"frame": "world"})["reason"] == "unsupported_envelope"
    assert native.steps == 0

    def stop():
        raise ControlAbort("operator_stop")

    backend.set_tick_guard(stop)
    assert execute([0, 0]) == {"status": "failed", "controls": 0, "reason": "operator_stop"}
    assert native.steps == 0
    backend.set_tick_guard(None)
    clock = []
    backend.set_recorder(lambda step, time, *_: clock.append((step, time)))
    assert execute([0, 0]) == {"status": "ok", "controls": 1}
    assert clock == [(12, 0.05)]
    assert backend.score() == {
        "success": True,
        "scored": True,
        "terminated": True,
        "truncated": False,
        "control_steps": 1,
    }
    assert execute([0, 0])["reason"] == "native_boundary"


def test_native_step_error_preserves_unknown_execution_outcome():
    class LostReplyEnv(FakeEnv):
        def step(self, action):
            self.steps += 1
            raise ValueError("lost simulator reply")

    native = LostReplyEnv()
    backend = AlphaGymEnvBackend(lambda *_args, **_kwargs: native, "libero_pro", "spatial/0", {}, {})
    backend.reset({"seed": 0})
    with pytest.raises(ValueError, match="lost simulator reply"):
        backend.execute("native_step", {"action": [0, 0]}, max_controls=1)
    assert native.steps == 1


def test_pddlstream_geometry_is_train_only_and_planning_does_not_step():
    class FrankaEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.action_spec.contract = "dual_franka_world_delta_rotvec_width_m_v1"
            self.action_spec.shape = (14,)

        def robot_state(self, _arm):
            return {"ee_pose_wxyz": [0.4, 0, 0.3, 1, 0, 0, 0], "gripper_width_m": 0.08}

    native = FrankaEnv()

    def plan(env, *, timeout):
        assert env is native and timeout > 0
        return {"feasible": False, "reason": "no_certified_candidate"}

    backend = AlphaGymEnvBackend(
        lambda *_args, **_kwargs: native, "dual_franka", "block_transfer", {}, {}, task_planner=plan
    )
    with pytest.raises(ValueError, match="only on training cases"):
        backend.reset({"split": "development"})
    backend.reset({"partition": "train", "seed": 0})
    receipt = backend.execute("plan_task", {}, max_controls=0)
    assert receipt == {
        "status": "failed",
        "controls": 0,
        "reason": "no_certified_candidate",
        "evidence": {"feasible": False},
    }
    assert native.steps == 0


def test_cartesian_motion_maintains_commanded_gripper_width_against_contact():
    class FrankaEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.action_spec.contract = "dual_franka_world_delta_rotvec_width_m_v1"
            self.action_spec.shape = (14,)
            self.action_spec.low = self.action_spec.high = None
            self.actions = []
            self.widths = np.full(2, 0.08)
            self.positions = np.array([[-0.3, 0, 0.3], [0.3, 0, 0.3]])

        @staticmethod
        def prepare(value):
            return np.asarray(value)

        def robot_state(self, arm):
            index = ("left", "right").index(arm)
            return {"ee_pose_wxyz": [*self.positions[index], 1, 0, 0, 0], "gripper_width_m": self.widths[index]}

        def step(self, action):
            self.actions.append(action.copy())
            accepted = bool(action[6] != 0.03)
            if accepted:
                self.widths = np.maximum(action[6::7], 0.046)
                self.positions += action.reshape(2, 7)[:, :3]
            return self.observation(), 0.0, False, False, {"success": None, "supervisor": {"accepted": accepted}}

    native = FrankaEnv()
    backend = AlphaGymEnvBackend(
        lambda *_args, **_kwargs: native,
        "dual_franka",
        "free_play",
        {},
        {},
        cartesian_step_m=0.008,
    )
    backend.reset({"seed": 0})

    def set_width(width):
        return backend.execute("gripper_set", {"arm": "left", "width_m": width}, max_controls=2)

    def lift():
        return backend.execute(
            "ee_move",
            {"arm": "left", "mode": "delta", "position": [0.015, 0, 0.02]},
            max_controls=3,
        )

    assert set_width(0.04)["status"] == "ok"
    assert native.robot_state("left")["gripper_width_m"] == 0.046
    assert lift()["status"] == "ok"
    np.testing.assert_array_equal(native.actions[-1][6::7], [0.04, 0.08])
    assert set_width(0.03)["reason"] == "motion_blocked"
    assert lift()["status"] == "ok"
    np.testing.assert_array_equal(native.actions[-1][6::7], [0.04, 0.08])
    action = np.zeros(14)
    action[6::7] = [0.035, 0.08]
    assert backend.execute("native_step", {"action": action}, max_controls=1)["status"] == "ok"
    assert lift()["status"] == "ok"
    np.testing.assert_array_equal(native.actions[-1][6::7], [0.035, 0.08])
    assert max(np.linalg.norm(action[:3]) for action in native.actions) == pytest.approx(0.008)


def test_native_composition_binds_contract_and_rejects_relabeling_before_reset():
    protocol = "franka_dual_pnp_compose/v1"
    case = dict(
        task_id="composition/dev_alpha",
        instance=1,
        split="dev",
        seed=11,
        protocol_id=protocol,
        manifest_sha256="e" * 64,
    )
    resolved = SimpleNamespace(**case)
    info = {**case, "replica_index": 1, "success": False}
    native = FakeEnv()
    native.action_spec = SimpleNamespace(
        contract="dual_franka_joint_position_width_force_v1", shape=(18,), frame="joint"
    )
    native.reset = lambda: (native.observation(), info)
    opened = []

    def resolve(name, **kwargs):
        assert name == protocol
        assert kwargs == {"task": case["task_id"], "split": "dev", "seed": 11, "instance": 1}
        return resolved

    def factory(item):
        opened.append(item)
        return native

    backend = AlphaGymEnvBackend(factory, "dual_franka", "composition", {}, {}, resolve_case=resolve)
    row = {**case, "partition": "development"}
    for override in (
        dict(partition="train"),
        dict(instruction="override"),
        dict(partition="final"),
        dict(manifest_sha256="stale"),
        dict(replica_index=2),
    ):
        with pytest.raises(ValueError):
            backend.reset({**row, **override})
    assert not opened
    backend.reset(row)
    assert opened == [resolved]
    assert backend.capabilities == {"native_step"}
    assert backend.case_identity["instance"] == 1
    assert backend.case_identity["manifest_sha256"] == case["manifest_sha256"]
    info["seed"] = 22
    with pytest.raises(ValueError, match="reset differs"):
        backend.reset(row)
    assert backend._env is None
