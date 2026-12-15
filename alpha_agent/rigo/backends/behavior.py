"""BEHAVIOR-1K challenge adapters for the pinned OmniGibson evaluator."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from hashlib import file_digest
from importlib import import_module
import json
from math import cos, sin
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Event, Thread
import time

import numpy as np

from ..core.errors import ControlAbort
from .common import finite_vector as _vector, format_result as _format_result
from .household import HOUSEHOLD_TOOLS, MobileHousehold, TickControl, state_digest
from .household_vision import yaw_matrix
from .transfer_identity import loaded_checkout, source_identity

BEHAVIOR_TAG = "v3.9.3-post2"
BEHAVIOR_REVISION = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
BEHAVIOR_STOCK_RUNNER = "behavior-stock-websocket"
WRAPPER = "omnigibson.eval.wrappers.RGBDFullResWrapper"
_TASK_CATALOG = Path("docs/challenge/task_data.json")
_CAMERAS = {
    "left_wrist": ("robot_r1:left_realsense_link:Camera:0", 480, 388.6639),
    "right_wrist": ("robot_r1:right_realsense_link:Camera:0", 480, 388.6639),
    "head": ("robot_r1:zed_link:Camera:0", 720, 306.0),
}
_OPTICAL_AXES = np.diag([1, -1, -1])
_STOCK_ACTIONS = {
    "base": slice(0, 3),
    "trunk": slice(3, 7),
    "arm_left": slice(7, 14),
    "gripper_left": slice(14, 15),
    "arm_right": slice(15, 22),
    "gripper_right": slice(22, 23),
}
_STOCK_PROPRIO = {
    "base_qvel": slice(0, 3),
    "arm_left_qpos": slice(3, 10),
    "eef_left_pos": slice(17, 20),
    "eef_left_quat": slice(20, 24),
    "gripper_left_qpos": slice(24, 26),
    "arm_right_qpos": slice(28, 35),
    "eef_right_pos": slice(42, 45),
    "eef_right_quat": slice(45, 49),
    "gripper_right_qpos": slice(49, 51),
    "trunk_qpos": slice(53, 57),
}


def _as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _matrix(quat):
    q = _vector(quat, 4)
    if not np.linalg.norm(q):
        raise ValueError("Camera orientation quaternion has zero norm")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _observation(raw, instruction, robot_name, sensor_names, size_and_focal=None, intrinsics=None):
    """Keep onboard RGB-D, robot-relative calibration, and proprioception only."""
    proprio = _as_array(raw[f"{robot_name}::proprio"]).reshape(-1).copy()
    poses = _as_array(raw[f"{robot_name}::cam_rel_poses"]).reshape(-1, 7)
    if len(poses) != len(sensor_names):
        raise ValueError("BEHAVIOR camera names and relative poses do not match")
    cameras = {}
    for role, pose in zip(sensor_names, poses, strict=True):
        prefix = sensor_names[role]
        rgb = _as_array(raw[f"{prefix}::rgb"])
        if rgb.ndim == 4 and rgb.shape[0] == 1:
            rgb = rgb[0]
        if rgb.ndim != 3 or rgb.shape[-1] not in {3, 4}:
            raise ValueError(f"Invalid BEHAVIOR {role} RGB layout")
        depth = _as_array(raw[f"{prefix}::depth_linear"]).reshape(rgb.shape[:2])
        if size_and_focal is not None:
            size, focal = size_and_focal[role]
            if rgb.shape[:2] != (size, size):
                raise ValueError(f"BEHAVIOR {role} resolution does not match the pinned RGB-D wrapper")
            center = size / 2
            intrinsic = np.array([[focal, 0, center], [0, focal, center], [0, 0, 1]])
        else:
            intrinsic = intrinsics(role)
        transform = np.eye(4)
        transform[:3, :3] = _matrix(pose[3:]) @ _OPTICAL_AXES
        transform[:3, 3] = pose[:3]
        cameras[role] = {
            "rgb": np.ascontiguousarray(rgb[..., :3]),
            "depth": depth,
            "intrinsics": intrinsic,
            "camera_to_world": transform,
            "frame": "base",
        }
    return {"instruction": instruction, "proprio": proprio, "cameras": cameras}


def _initial_gripper(proprio):
    return {
        arm: (1.0 if np.sum(np.abs(proprio[_STOCK_PROPRIO[f"gripper_{arm}_qpos"]])) > 0.04 else -1.0)
        for arm in ("left", "right")
    }


def _default_actuator(proprio, grip):
    action = np.zeros(23, np.float32)
    for name in ("arm_left", "arm_right", "trunk"):
        action[_STOCK_ACTIONS[name]] = proprio[_STOCK_PROPRIO[f"{name}_qpos"]]
    for arm in grip:
        action[_STOCK_ACTIONS[f"gripper_{arm}"]] = grip[arm]
    return action


def _base_error(pose, goal):
    x, y, yaw = goal - pose
    return np.array([cos(pose[2]) * x + sin(pose[2]) * y, -sin(pose[2]) * x + cos(pose[2]) * y, yaw])


def _metrics_for_report(metrics):
    if "q_score" in metrics:
        metrics["partial"] = float(metrics["q_score"]["final"])
    if "normalized_time" in metrics.get("time", {}):
        metrics["normalized_time"] = float(metrics["time"]["normalized_time"])
    distance = metrics.get("normalized_agent_distance", {})
    if "base" in distance:
        metrics["normalized_base_distance"] = float(distance["base"])
    hands = [float(distance[arm]) for arm in ("left", "right") if arm in distance]
    if hands:
        metrics["normalized_eef_distance"] = sum(hands) / len(hands)
    return metrics


@lru_cache(maxsize=8)
def _task_instructions(root):
    if root is None:
        raise ValueError("A pinned BEHAVIOR source root is required for public task instructions")
    path = Path(root) / _TASK_CATALOG
    if not path.is_file():
        raise ValueError(f"The pinned BEHAVIOR public instruction catalog is missing: {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    return {row["id"]: row for row in rows}


def _formal_goal(root, task):
    path = Path(root) / "bddl3/bddl/activity_definitions" / task / "problem0.bddl"
    if not path.is_file():
        raise ValueError(f"Public BDDL goal definition is missing for {task!r}")
    definition = re.sub(r";[^\n]*", "", path.read_text(encoding="utf-8"))
    goal = re.search(r"\(:goal\b", definition, flags=re.IGNORECASE)
    if goal is None:
        raise ValueError(f"No public BDDL goal found for {task!r}")
    depth = 0
    for stop in range(goal.start(), len(definition)):
        char = definition[stop]
        depth += (char == "(") - (char == ")")
        if depth == 0:
            return " ".join(definition[goal.start() : stop + 1].split())
    raise ValueError(f"Unterminated public BDDL goal for {task!r}")


def _public_instruction(case, source_root):
    instruction = case.get("instruction")
    if instruction is None:
        task = case["task_id"]
        record = _task_instructions(source_root).get(task, {})
        instruction = record.get("instruction")
        if not instruction and record.get("name"):
            instruction = f"{record['name']}. Public goal definition {_formal_goal(source_root, task)}"
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f"No public BEHAVIOR instruction for {case['task_id']!r}")
    return instruction


class _R1Moves:
    """Drive stock R1Pro actuators using only the allowed state and robot kinematics."""

    frequency = 30

    def _base(self, args, limit):
        goal = _vector([args["forward_m"], args["lateral_m"], args["yaw_rad"]], 3)
        pose = np.zeros(3)
        while self._available(limit):
            error = _base_error(pose, goal)
            if np.linalg.norm(error[:2]) <= 0.025 and abs(error[2]) <= 0.04:
                return True
            action = self._hold()
            action[self.action_idx["base"]] = np.clip(2.5 * error / [0.75, 0.75, 1.0], -0.7, 0.7)
            self.step_native(action)
            velocity = self._proprio("base_qvel")
            yaw = pose[2]
            pose += (
                np.array(
                    [
                        cos(yaw) * velocity[0] - sin(yaw) * velocity[1],
                        sin(yaw) * velocity[0] + cos(yaw) * velocity[1],
                        velocity[2],
                    ]
                )
                / self.frequency
            )
        error = _base_error(pose, goal)
        return np.linalg.norm(error[:2]) <= 0.025 and abs(error[2]) <= 0.04

    def _gripper(self, args, limit):
        arm = self._arm(args)
        gap = float(args["width_m"])
        if not 0 <= gap <= 0.10:
            raise ValueError("R1Pro gripper width must be in [0, 0.10] m")
        self.grip[arm] = 1.0 if gap >= 0.04 else -1.0
        for _ in range(10):
            if not self._available(limit):
                break
            self.step_native(self._hold())
        return abs(gap - np.sum(np.abs(self._proprio(f"gripper_{arm}_qpos")))) <= 0.025

    def _arm(self, args):
        arm = args.get("arm", "arm")
        if arm == "arm":
            return "right"
        if arm not in {"left", "right"}:
            raise ValueError("Expected a left or right arm")
        return arm

    def _ee(self, args, limit):
        from scipy.spatial.transform import Rotation

        if args.get("frame", "base") != "base":
            raise ValueError("BEHAVIOR Cartesian goals must use the observable robot base frame")
        arm = self._arm(args)
        position = _vector(args["position"], 3)
        current = Rotation.from_quat(self._proprio(f"eef_{arm}_quat"))
        rotation = args.get("rotation")
        target_rotation = current if rotation is None else Rotation.from_rotvec(_vector(rotation, 3))
        if args.get("mode", "absolute") == "delta":
            position = self._proprio(f"eef_{arm}_pos") + position
            if rotation is not None:
                target_rotation = target_rotation * current
        while True:
            delta = position - self._proprio(f"eef_{arm}_pos")
            current = Rotation.from_quat(self._proprio(f"eef_{arm}_quat"))
            angle = (target_rotation * current.inv()).as_rotvec()
            if np.linalg.norm(delta) <= 0.025 and np.linalg.norm(angle) <= 0.15:
                return True
            if not self._available(limit):
                return False
            jacobian = self._jacobian(arm)
            error = np.r_[np.clip(delta, -0.035, 0.035), np.clip(angle, -0.14, 0.14)]
            correction = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6) * 0.02**2, error)
            action = self._hold()
            action[self.action_idx[f"arm_{arm}"]] += np.clip(correction, -0.10, 0.10)
            self.step_native(action)

    def _available(self, limit):
        return self.steps < limit and not (self.terminated or self.truncated)

    def execute(self, name, args, *, max_controls):
        if name not in self.capabilities:
            return _format_result("failed", 0, "unsupported_tool")
        if max_controls <= 0:
            return _format_result("failed", 0, "control_budget")
        started = self.steps
        methods = {
            "base_move": self._base,
            "gripper_set": self._gripper,
            "ee_move": self._ee,
            "turn_head": getattr(self, "_head", None),
            "torso_move": getattr(self, "_torso", None),
        }
        try:
            ok = methods[name](args, started + max_controls)
        except ValueError:
            if self.steps == started:
                raise
            return _format_result("failed", self.steps - started, "controller_rejected_during_execution")
        return _format_result(
            "ok" if ok else "failed", self.steps - started, None if ok else "postcondition_unverified"
        )


class BehaviorAdapter(_R1Moves):
    """Use the official scene loader, preprocessor and metric implementation in process."""

    def __init__(self, config, *, og, torch, evaluator, utils, omegaconf):
        self.config = config
        self.og, self.th, self.evaluator, self.utils, self.omega = og, torch, evaluator, utils, omegaconf
        self.driver = None
        self.key = None
        self.identity = {}
        self.custom_robot = config.get("robot_config")
        self.capabilities = (
            {"turn_head"} if self.custom_robot else {"base_move", "gripper_set", "ee_move", "torso_move"}
        )
        self._ticks = TickControl()
        self._mobile_odom = np.zeros(3)
        self.household = None
        mobile = config.get("mobile_household", False)
        if type(mobile) is not bool or (mobile and self.custom_robot):
            raise ValueError("BEHAVIOR mobile household mode requires the stock calibrated R1Pro")
        if mobile:
            self.capabilities |= HOUSEHOLD_TOOLS
            self.embodiment = {
                "name": "behavior-r1pro",
                "arms": ["left", "right"],
                "frames": ["world"],
                "control_hz": self.frequency,
                "gripper_width_m": [0.0, 0.08],
                "cameras": list(_CAMERAS),
            }
            self.household = MobileHousehold(
                observe=self.observe,
                base_pose=self._mobile_base,
                end_effector=self._mobile_position,
                grip_width=self._mobile_width,
                move_arm=self._mobile_move_arm,
                move_base=self._base,
                gripper=self._gripper,
                arm_name=self._arm,
                open_width=0.08,
                check_waypoint=self._ticks.check_waypoint,
            )

    @property
    def backend_features(self):
        return self._ticks.features(self.household is not None)

    @property
    def state(self):
        return self.driver.instance_eval_states[0]

    @property
    def robot(self):
        return self.state.env_accessor.robot

    def reset(self, case):
        task, split, seed = case["task_id"], case["split"], int(case.get("seed", 0))
        if split not in {"public_test", "train"} or task not in self.utils.TASK_NAMES_TO_INDICES:
            raise ValueError("Unknown task or unsupported BEHAVIOR reset split")
        self.utils.seed_everything(seed)
        key = task, split, seed
        if self.key != key:
            self.close()
            cfg = self.omega.create(
                {
                    "env_wrapper": {"_target_": WRAPPER},
                    "policy_name": "local",
                    "model": {"_target_": "omnigibson.eval.policies.LocalPolicy", "action_dim": None},
                    "headless": True,
                    "partial_scene_load": True,
                    "max_steps": None,
                    "write_video": False,
                    "mode": split,
                    "seed": seed,
                    "num_envs": 1,
                    "task": {"name": task},
                    "robot": self.omega.load(self.custom_robot) if self.custom_robot else None,
                }
            )
            self.driver = self.evaluator.BatchedEvaluator(cfg)
            self.key = key
        (native_id,) = self.evaluator.resolve_instance_ids(task, [int(case["instance"])], mode=split)
        self.driver.load_batch({0: native_id})
        self.action_idx = {name: _as_array(value) for name, value in self.robot.controller_action_idx.items()}
        if self.custom_robot:
            if self.robot.model != "tiago" or len(self.action_idx.get("camera", ())) != 2:
                raise ValueError("turn_head requires a Tiago with a two-joint physical camera controller")
        else:
            for name, span in _STOCK_ACTIONS.items():
                if not np.array_equal(self.action_idx.get(name), np.arange(span.start, span.stop)):
                    raise ValueError("Loaded R1Pro actuator layout differs from the pinned native protocol")
        self.steps = 0
        self.terminated = self.truncated = False
        self.grip = {} if self.custom_robot else _initial_gripper(self._raw_proprio())
        self.instruction = _public_instruction(case, self.identity.get("source_root", self.config.get("source_root")))
        if self.household is not None:
            self._mobile_odom.fill(0)
            self.household.reset()
            self.case_identity = {"reset_sha256": state_digest(_as_array(self.og.sim.dump_state(serialized=True)))}
            self._record_tick()
        return self.observe()

    def _raw_proprio(self):
        return _as_array(self.state.obs[f"{self.robot.name}::proprio"]).reshape(-1)

    def _proprio(self, field):
        return self._raw_proprio()[_STOCK_PROPRIO[field]]

    def observe(self):
        if self.custom_robot:

            def intrinsics(role):
                name = self.driver.robot_camera_names[role].split("::", 1)[1]
                return _as_array(self.robot.sensors[name].intrinsic_matrix)

            fixed = None
        else:
            fixed = {role: (value[1], value[2]) for role, value in _CAMERAS.items()}
            intrinsics = None
        observation = _observation(
            self.state.obs,
            self.instruction,
            self.robot.name,
            self.driver.robot_camera_names,
            fixed,
            intrinsics,
        )
        if self.household is not None:
            base, yaw = self._mobile_base()
            frame_transform = np.eye(4)
            frame_transform[:3, :3] = yaw_matrix(yaw)
            frame_transform[:3, 3] = base
            for view in observation["cameras"].values():
                view["camera_to_world"] = frame_transform @ view["camera_to_world"]
                view["frame"] = "world"
            robot = self._mobile_readings()
            observation.update(
                robot={**robot, "arm": dict(robot["right"])},
                objects=self.household.relations,
                base_pose={"position": base.tolist(), "yaw_rad": yaw, "frame": "world"},
            )
        return observation

    def _mobile_base(self):
        return np.r_[self._mobile_odom[:2], 0.0], float(self._mobile_odom[2])

    def _mobile_position(self, arm):
        base, yaw = self._mobile_base()
        return base + yaw_matrix(yaw) @ self._proprio(f"eef_{arm}_pos")

    def _mobile_width(self, arm):
        return float(np.sum(np.abs(self._proprio(f"gripper_{arm}_qpos"))))

    def _mobile_move_arm(self, args, limit):
        base, yaw = self._mobile_base()
        position = yaw_matrix(yaw).T @ (_vector(args["position"], 3) - base)
        return self._ee({**args, "position": position, "frame": "base"}, limit)

    def _mobile_readings(self):
        from scipy.spatial.transform import Rotation

        _, yaw = self._mobile_base()
        robot = {}
        for arm in ("left", "right"):
            orientation = Rotation.from_euler("z", yaw) * Rotation.from_quat(self._proprio(f"eef_{arm}_quat"))
            quat, width = orientation.as_quat(), self._mobile_width(arm)
            result = {
                "ee_pose_wxyz": np.r_[self._mobile_position(arm), quat[3], quat[:3]].tolist(),
                "gripper_width_m": width,
                "gripper_open": width > 0.064,
                "open_width_m": 0.08,
                "frame": "world",
            }
            if held := self.household.held_ref(arm):
                result["held_ref"] = held
                result["observed_lift_ref"] = held
            elif self.household.verified_empty(arm):
                result["in_contact"] = False
            robot[arm] = result
        return robot

    def inject_grasp_miss(self):
        return self.household is not None and self.household.inject_grasp_miss()

    def set_tick_guard(self, guard):
        self._ticks.guard = guard

    def set_recorder(self, recorder):
        self._ticks.recorder = recorder

    def _record_tick(self, action=None):
        if self._ticks.recorder is None or self.household is None:
            return
        robot = self._mobile_readings()
        if action is not None:
            for arm, values in robot.items():
                values["controller_action"] = action[_STOCK_ACTIONS[f"arm_{arm}"]].tolist()
        self._ticks.recorder(self.steps, self.steps / self.frequency, robot, None, lambda: self.observe()["cameras"])

    def _hold(self):
        if not self.custom_robot:
            return _default_actuator(self._raw_proprio(), self.grip)
        action = np.zeros(self.robot.action_dim, np.float32)
        q = _as_array(self.robot.get_joint_positions())
        for name, idx in self.action_idx.items():
            joints = _as_array(self.robot.controller_joint_idx[name])
            if len(idx) == len(joints) and name != "base":
                action[idx] = q[joints]
        return action

    def _link_jacobian(self, controller_name, link, dofs):
        # The native IK controller uses the same robot-only PhysX relative Jacobian.
        view = import_module("omnigibson.utils.usd_utils").ControllableObjectViewAPI
        controllers = import_module("omnigibson.controllers.controller_view").ControllerView
        key, number = self.robot._controllers[controller_name]
        controller = controllers._controller_groups[key]
        row = int(controller.view_row_indices[number])
        routing_path = controller.routing_path
        q = view.get_all_joint_positions(routing_path)
        jac = view.get_all_relative_jacobians(routing_path)
        link_row = int(view.get_link_index(routing_path, link)) - 1
        columns = _as_array(dofs) + jac.shape[-1] - q.shape[-1]
        return _as_array(jac[row, link_row])[:, columns]

    def _jacobian(self, arm):
        return self._link_jacobian(f"arm_{arm}", self.robot.eef_link_names[arm], self.robot.arm_control_idx[arm])

    def _torso(self, args, limit):
        delta = float(args["delta_m"])
        if not -0.20 <= delta <= 0.20:
            raise ValueError("R1Pro relative torso travel must be within ±0.20 m")
        transforms = import_module("omnigibson.utils.transform_utils")
        link_name = self.robot.trunk_link_names[-1]
        link = self.robot.links[link_name]

        def height():
            position, _ = transforms.relative_pose_transform(
                *link.get_position_orientation(),
                *self.robot.get_position_orientation(),
            )
            return float(position[2])

        target = height() + delta
        while self._available(limit):
            error = target - height()
            if abs(error) < 0.015:
                return True
            jacobian = self._link_jacobian("trunk", link_name, self.robot.trunk_control_idx)[2]
            change = 0.4 * error * jacobian / (jacobian @ jacobian + 0.01)
            action = self._hold()
            action[self.action_idx["trunk"]] += np.clip(change, -0.06, 0.06)
            self.step_native(action)
        return abs(target - height()) < 0.015

    def _head(self, args, limit):
        camera = self.action_idx["camera"]
        joints = _as_array(self.robot.controller_joint_idx["camera"])
        goal = _as_array(self.robot.get_joint_positions())[joints] + _vector([args["yaw_rad"], args["pitch_rad"]], 2)
        while self._available(limit):
            action = self._hold()
            action[camera] = goal
            self.step_native(action)
            if np.linalg.norm(_as_array(self.robot.get_joint_positions())[joints] - goal) <= 0.03:
                return True
        return False

    def step_native(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError("BEHAVIOR episode is already finished")
        action = _vector(action, self.robot.action_dim)
        self._ticks.before_tick()
        self._ticks.check_measured(self.household)
        terminated, truncated, _ = self.driver._apply_actions(
            self.th.as_tensor(action[None], dtype=self.th.float32), [0]
        )
        self.steps += 1
        self.terminated, self.truncated = bool(terminated[0]), bool(truncated[0])
        if self.household is not None:
            velocity = self._proprio("base_qvel")
            yaw = self._mobile_odom[2]
            self._mobile_odom[:2] += (yaw_matrix(yaw) @ np.r_[velocity[:2], 0])[:2] / self.frequency
            self._mobile_odom[2] += velocity[2] / self.frequency
        self._record_tick(action)
        self._ticks.check_measured(self.household)

    def execute(self, name, args, *, max_controls):
        started = self.steps
        try:
            if self.household is not None and name in HOUSEHOLD_TOOLS:
                if max_controls <= 0:
                    return _format_result("failed", 0, "control_budget")
                reason, evidence = self.household.execute(name, args, started + max_controls)
                return _format_result("failed" if reason else "ok", self.steps - started, reason, **evidence)
            if self.household is not None:
                self.household.invalidate_contact_evidence()
            return super().execute(name, args, max_controls=max_controls)
        except ControlAbort as error:
            return _format_result("failed", self.steps - started, str(error))
        except ValueError:
            if self.steps == started:
                raise
            return _format_result("failed", self.steps - started, "controller_rejected_during_execution")

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        return self._ticks.bounded(self.execute, name, args, max_controls=max_controls, envelope=envelope, lease=lease)

    def score(self):
        score = {
            "success": bool(self.state.env_accessor.success),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "controls": self.steps,
        }
        if self.terminated or self.truncated:
            for metric in self.state.metrics:
                score.update(metric.aggregate())
        return _metrics_for_report(score)

    def close(self):
        if self.driver is not None:
            self.driver.env.close()
            self.driver = None
            self.key = None


def build(config):
    try:
        og = import_module("omnigibson")
        th = import_module("torch")
        omega = import_module("omegaconf").OmegaConf
        macros = import_module("omnigibson.macros").gm
    except ImportError as error:
        raise RuntimeError(f"BEHAVIOR requires the pinned OmniGibson {BEHAVIOR_TAG} runtime and Isaac Sim") from error
    macros.HEADLESS = True
    macros.RENDER_VIEWER_CAMERA = False
    evaluator = import_module("omnigibson.eval.evaluator")
    utils = import_module("omnigibson.eval.utils.eval_utils")
    adapter = BehaviorAdapter(config, og=og, torch=th, evaluator=evaluator, utils=utils, omegaconf=omega)
    loaded = loaded_checkout(og, BEHAVIOR_REVISION, "OmniGibson/omnigibson", config.get("source_root"))
    adapter.identity = {**native_identity(loaded), "torch": th.__version__, "numpy": np.__version__}
    return adapter


def native_capabilities(config):
    """Capabilities of the stock challenge websocket profile."""
    if config.get("robot_config"):
        raise ValueError("Use the in-process Tiago capability fixture with a custom robot config")
    capabilities = {"base_move", "gripper_set"}
    if config.get("kinematics_factory"):
        capabilities.add("ee_move")
    return capabilities


def _msgpack_numpy(obj):
    if b"__ndarray__" not in obj:
        return obj
    dtype = np.dtype(obj[b"dtype"])
    if dtype.kind not in "biuf":
        raise ValueError("Unsupported BEHAVIOR ndarray type")
    buffer = obj[b"data"]
    return np.frombuffer(buffer, dtype=dtype).reshape(obj[b"shape"])


def _array_for_msgpack(obj):
    if not isinstance(obj, np.ndarray):
        raise TypeError(f"Cannot encode {type(obj).__name__}")
    return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}


class _Bridge:
    """Pair each evaluator observation with exactly one native action."""

    def __init__(self):
        self.observations = Queue()
        self.actions = Queue()
        self.stopped = Event()

    def handle(self, socket):
        import msgpack

        socket.send(msgpack.packb({}))
        for payload in socket:
            request = msgpack.unpackb(payload, raw=False, object_hook=_msgpack_numpy, strict_map_key=False)
            if request.get("reset") is True:
                continue
            self.observations.put(request)
            while not self.stopped.is_set():
                try:
                    action = self.actions.get(timeout=0.2)
                    break
                except Empty:
                    continue
            else:
                return
            socket.send(msgpack.packb({"action": action}, default=_array_for_msgpack))


class _RemoteBehavior(_R1Moves):
    def __init__(self, config, bridge, process, deadline, *, check_stop=None):
        self.capabilities = native_capabilities(config)
        self.bridge, self.process, self.deadline = bridge, process, deadline
        self.source_root = config["source_root"]
        self._check_stop = check_stop
        self.action_idx = _STOCK_ACTIONS
        self.steps = 0
        self.terminated = self.truncated = False
        self.kinematics = None
        if factory := config.get("kinematics_factory"):
            module, separator, name = factory.partition(":")
            if not separator:
                raise ValueError("kinematics_factory must use module:factory")
            self.kinematics = getattr(import_module(module), name)(config["kinematics"])

    def _receive(self):
        while (remaining := self.deadline - time.monotonic()) > 0:
            if self._check_stop is not None:
                self._check_stop()
            try:
                return self.bridge.observations.get(timeout=min(0.2, remaining))
            except Empty:
                if self.process.poll() is not None:
                    return None
        raise TimeoutError("BEHAVIOR evaluator did not finish within its wall-time budget")

    def reset(self, case):
        self.instruction = _public_instruction(case, self.source_root)
        self.raw = self._receive()
        if self.raw is None:
            raise RuntimeError("BEHAVIOR evaluator exited before sending an initial observation")
        self.grip = _initial_gripper(self._raw_proprio())
        return self.observe()

    def _raw_proprio(self):
        return _as_array(self.raw["robot_r1::proprio"]).reshape(61)

    def _proprio(self, field):
        return self._raw_proprio()[_STOCK_PROPRIO[field]]

    def observe(self):
        cameras = {role: f"robot_r1::{value[0]}" for role, value in _CAMERAS.items()}
        fixed = {role: (value[1], value[2]) for role, value in _CAMERAS.items()}
        return _observation(self.raw, self.instruction, "robot_r1", cameras, fixed)

    def _hold(self):
        return _default_actuator(self._raw_proprio(), self.grip)

    def _jacobian(self, arm):
        jacobian = np.asarray(self.kinematics.jacobian(arm, self._raw_proprio().copy()), dtype=float)
        if jacobian.shape != (6, 7) or not np.isfinite(jacobian).all():
            raise ValueError("Expected a finite 6-by-7 robot-relative arm Jacobian")
        return jacobian

    def step_native(self, action):
        if self.terminated:
            raise RuntimeError("BEHAVIOR evaluator is already finished")
        shape = _vector(action, 23).astype(np.float32, copy=False)[None]
        self.bridge.actions.put(shape)
        self.steps += 1
        received = self._receive()
        if received is None:
            self.terminated = True
        else:
            self.raw = received

    def execute(self, name, args, *, max_controls):
        result = super().execute(name, args, max_controls=max_controls)
        if self.terminated:
            result.setdefault("evidence", {})["terminal_observation_available"] = False
        return result

    def score(self):
        return {"success": False, "terminated": self.terminated, "truncated": self.truncated, "controls": self.steps}


class _VerifiedRemoteBehavior(_RemoteBehavior):
    """Adapt the stock policy socket to Rigo's simulator execution boundary."""

    def __init__(self, config, bridge, process, deadline, identity, cancelled):
        super().__init__(config, bridge, process, deadline, check_stop=self._stop_if_cancelled)
        self.identity = identity
        self.capabilities = frozenset(self.capabilities)
        self.cancelled = cancelled
        self.stopped = Event()
        self._ticks = TickControl()
        self._ticks.guard = self._stop_if_cancelled

    def _stop_if_cancelled(self):
        if self.stopped.is_set() or (self.cancelled is not None and self.cancelled()):
            raise ControlAbort("operator_stop")

    def close(self):
        self.stopped.set()

    def reset(self, case):
        if self.steps or hasattr(self, "raw"):
            raise RuntimeError("A stock BEHAVIOR process accepts only one frozen reset")
        observation = super().reset(case)
        self._sent_grip = dict(self.grip)
        self.case_identity = {
            "case_id": case["id"],
            "task_id": case["task_id"],
            "native_split": case["split"],
            "instance_id": 301 + int(case["instance"]),
            "seed": int(case.get("seed", 0)),
            "initial_sensor_sha256": state_digest(self._raw_proprio(), self.raw["robot_r1::cam_rel_poses"]),
        }
        return observation

    def observe(self):
        observation = super().observe()
        robot = {}
        if not self.terminated:
            for arm in ("left", "right"):
                position = self._proprio(f"eef_{arm}_pos")
                rotation = self._proprio(f"eef_{arm}_quat")
                width = float(np.sum(np.abs(self._proprio(f"gripper_{arm}_qpos"))))
                if np.all(np.isfinite(np.r_[position, rotation, width])) and np.linalg.norm(rotation) > 0:
                    robot[arm] = {
                        "ee_pose_wxyz": np.r_[position, rotation[3], rotation[:3]].tolist(),
                        "gripper_width_m": width,
                        "frame": "base",
                    }
        return {**observation, "robot": robot}

    def step_native(self, action):
        self._ticks.before_tick()
        if time.monotonic() >= self.deadline:
            raise TimeoutError("BEHAVIOR evaluator did not finish within its wall-time budget")
        super().step_native(action)
        self._sent_grip = {arm: float(action[self.action_idx[f"gripper_{arm}"]][0]) for arm in self.grip}

    def execute(self, name, args, *, max_controls):
        started = self.steps
        try:
            result = super().execute(name, args, max_controls=max_controls)
        except ControlAbort as error:
            return _format_result("failed", self.steps - started, str(error))
        finally:
            # A command that changed the target but sent no control must not affect neutral holds.
            self.grip = dict(self._sent_grip)
        if self.terminated and self.steps > started:
            return {**result, "status": "failed", "reason": "terminal_observation_unavailable"}
        return result

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if "workspace" in lease or lease.get("require_control_rate"):
            return _format_result("failed", 0, "unsupported_envelope")
        return self._ticks.bounded(self.execute, name, args, max_controls=max_controls, envelope=envelope, lease=lease)

    def score(self):
        return {**super().score(), "scored": False}


def native_identity(config):
    if not config.get("source_root"):
        raise ValueError("Native BEHAVIOR evaluation requires a pinned source_root")
    root = Path(config["source_root"]).expanduser().resolve()
    entry = root / "OmniGibson" / "omnigibson" / "eval" / "eval.py"
    if not entry.is_file():
        raise ValueError(f"Native BEHAVIOR evaluator entry point is missing: {entry}")
    identity = source_identity(
        root,
        BEHAVIOR_REVISION,
        ("OmniGibson/omnigibson", "bddl3/bddl", str(_TASK_CATALOG)),
        "BEHAVIOR-1K",
    )
    with (root / _TASK_CATALOG).open("rb") as stream:
        identity["task_instruction_sha256"] = file_digest(stream, "sha256").hexdigest()
    return identity


_native_identity = native_identity


def native_command(config, case, output, *, port=None):
    """Use the upstream command and native horizon with one presampled case."""
    split = case["split"]
    instance = int(case["instance"])
    if split != "public_test" or not 0 <= instance < 20:
        raise ValueError("Official BEHAVIOR evaluation needs a public test instance in [0, 19]")
    if int(case.get("seed", 0)) != 0:
        raise ValueError("The official BEHAVIOR evaluator fixes the seed to zero")
    runtime = Path(config.get("runtime_python", sys.executable)).expanduser().absolute()
    if not runtime.is_file() or not os.access(runtime, os.X_OK):
        raise ValueError(f"BEHAVIOR Python is missing or not executable: {runtime}")
    command = [
        str(runtime),
        "-m",
        "omnigibson.eval.eval",
        "--task-name",
        case["task_id"],
        "--mode",
        split,
        "--instance-indices",
        str(instance),
        "--num-envs",
        "1",
        "--num-rollouts",
        "1",
        "--env-wrapper",
        WRAPPER,
        "--output-dir",
        str(output),
        "--write-video",
    ]
    if "development_max_steps" in config:
        steps = config["development_max_steps"]
        if instance < 10 or type(steps) is not int or steps < 1:
            raise ValueError("A shortened BEHAVIOR horizon is available only for development instances")
        command.extend(["--max-steps", str(steps)])
    if port is None:
        command.extend(["--policy", "local"])
    else:
        command.extend(["--policy", "websocket", "--host", "127.0.0.1", "--port", str(port)])
    return command


def _native_score(output, case):
    matches = list((output / "json").glob("*.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one native BEHAVIOR result in {output / 'json'}")
    native = json.loads(matches[0].read_text())
    expected = 301 + int(case["instance"])
    if (native["task"], native["instance_id"], native["rollout_id"]) != (case["task_id"], expected, 0):
        raise RuntimeError("Native BEHAVIOR result does not match the frozen case")
    if type(native["success"]) is not bool:
        raise ValueError("Native BEHAVIOR success must be Boolean")
    partial = float(native["q_score"]["final"])
    if not 0 <= partial <= 1:
        raise ValueError("BEHAVIOR partial success is outside [0, 1]")
    video = output / "videos" / f"{matches[0].stem}.mp4"
    if not video.is_file() or video.stat().st_size == 0:
        raise RuntimeError(f"Expected native BEHAVIOR video in {video}")
    return _metrics_for_report({**native, "terminated": native["success"], "truncated": not native["success"]})


@contextmanager
def _native_process(config, case, output, port):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", **config.get("env", {})}
    root = Path(config["source_root"]).expanduser().resolve() if config.get("source_root") else None
    if root:
        paths = [str(root / name) for name in ("OmniGibson", "bddl3", "joylo")]
        env["PYTHONPATH"] = os.pathsep.join([*paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    command = native_command(config, case, output, port=port)
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (output / "evaluator.log").open("wb") as log:
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=root, stdin=subprocess.DEVNULL
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


@contextmanager
def _native_evaluation(config, case, output, *, runner=None):
    from websockets.sync.server import serve

    output.mkdir(parents=True, exist_ok=False)
    identity = native_identity(config)
    if runner is not None:
        identity = {**identity, "runner": runner}
    (output / "runtime.json").write_text(json.dumps(identity, indent=2) + "\n")
    timeout = float(config.get("evaluation_timeout", 3600))
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("BEHAVIOR evaluation_timeout must be finite and positive")
    deadline = time.monotonic() + timeout
    bridge = _Bridge()
    with serve(bridge.handle, "127.0.0.1", 0, compression=None, max_size=32 << 20) as server:
        port = server.socket.getsockname()[1]
        thread = Thread(target=server.serve_forever, name="behavior-policy-server", daemon=True)
        thread.start()
        try:
            with _native_process(config, case, output, port) as child:
                yield bridge, child, deadline, identity
        finally:
            bridge.stopped.set()
            server.shutdown()
            thread.join(timeout=5)


@contextmanager
def open_stock_evaluation(config, case, output, *, cancelled=None):
    """Open the stock websocket backend for explicit Rigo qualification runs."""
    with _native_evaluation(config, case, output, runner=BEHAVIOR_STOCK_RUNNER) as (bridge, child, deadline, identity):
        adapter = _VerifiedRemoteBehavior(config, bridge, child, deadline, identity, cancelled)
        try:
            yield adapter
        finally:
            adapter.close()


def finish_stock_evaluation(adapter, case, output):
    """Drain the native horizon using neutral holds and then read the upstream artifacts."""
    dispatched = adapter.steps
    while not adapter.terminated:
        adapter.step_native(adapter._hold())
    code = adapter.process.wait(timeout=max(1.0, adapter.deadline - time.monotonic()))
    if code != 0:
        raise RuntimeError(f"Native BEHAVIOR evaluator exited with status {code}. See {output / 'evaluator.log'}")
    return {
        "score": _native_score(output, case),
        "held_controls": adapter.steps - dispatched,
        "native_controls": adapter.steps,
        "native_output": str(output),
    }


def evaluate_native(
    config, case, policy, *, output, profile, max_calls, max_controls, max_controls_per_call=400, segmenter=None
):
    """Run one frozen challenge case through the native executable and a typed policy."""
    from ..runtime.legacy_loop import run_episode

    output = Path(output).expanduser().resolve()
    with _native_evaluation(config, case, output) as (bridge, child, deadline, _):
        adapter = _RemoteBehavior(config, bridge, child, deadline)
        result = run_episode(
            adapter,
            case,
            policy,
            profile=profile,
            max_calls=max_calls,
            max_controls=max_controls,
            max_controls_per_call=max_controls_per_call,
            segmenter=segmenter,
            seed=case.get("seed", 0),
        )
        native = finish_stock_evaluation(adapter, case, output)
    return {**result, **native}
