"""RoboCasa365 v1.0.1 adapter using the native PandaOmron Gym action codec."""

from __future__ import annotations

from importlib import import_module
from math import isfinite

import numpy as np

from ..core.errors import ControlAbort
from .common import finite_vector as _vector, format_result as _format_result
from .household import HOUSEHOLD_TOOLS, MobileHousehold, TickControl, state_digest
from .household_vision import yaw_matrix
from .transfer_identity import loaded_checkout

ROBOCASA_REVISION = "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"
ROBOSUITE_REVISION = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
MUJOCO_VERSION = "3.3.1"
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
MOTION = frozenset({"ee_move", "gripper_set", "base_move", "torso_move"})
CONTACT = frozenset({"grasp", "place", "push", "open", "close"})
_PROPRIO = (
    "gripper_qpos",
    "base_position",
    "base_rotation",
    "end_effector_position_relative",
    "end_effector_rotation_relative",
)


def _scale_input(controller, command):
    """Invert RoboSuite's scale_action map for a bounded physical delta/rate."""
    low, high = np.asarray(controller.output_min), np.asarray(controller.output_max)
    input_low, input_high = np.asarray(controller.input_min), np.asarray(controller.input_max)
    return input_low + np.clip((command - low) / (high - low), 0, 1) * (input_high - input_low)


def _index(registry, task):
    for group, items in registry.TARGET_TASKS.items():
        if task in items:
            return group
    return None


def native_registry():
    """Return the installed upstream task groups and horizons for parity checks."""
    registry = import_module("robocasa.utils.dataset_registry")
    tasks = registry.ATOMIC_TASK_DATASETS | registry.COMPOSITE_TASK_DATASETS
    return [
        {"task": task, "group": _index(registry, task), "horizon": int(tasks[task]["horizon"])}
        for task in registry.TASK_SET_REGISTRY["target50"]
    ]


class RoboCasaAdapter:
    def __init__(self, config, *, gym, codec, camera_utils, registry):
        self.config = config
        self.gym, self.codec, self.camera_utils, self.registry = gym, codec, camera_utils, registry
        self.identity = {}
        self.depth = config.get("depth", True)
        if type(self.depth) is not bool:
            raise ValueError("RoboCasa depth must be Boolean")
        contacts = set(config.get("contact_tools", []))
        if not contacts <= CONTACT or contacts and not self.depth:
            raise ValueError("RoboCasa contact tools need RGB-D and a supported contact ID")
        self.capabilities = MOTION | contacts
        self.vla = None
        self.rldx = None
        if vla_factory := config.get("vla_factory"):
            module, separator, name = vla_factory.partition(":")
            if not separator:
                raise ValueError("vla_factory must use module:factory")
            self.vla = getattr(import_module(module), name)(config["vla"])
            self.capabilities |= {"vla_act"}
        elif config.get("vla", {}).get("kind") == "rldx":
            from ..runtime.tools.providers.rldx import build as build_rldx

            self.rldx = build_rldx(config["vla"])
            self.capabilities |= {"vla_act"}
        self.env = None
        self.key = None
        self.raw = None
        self._steps = 0
        self._grip = 0.0
        self._held = False
        self._held_visual = None
        self._ticks = TickControl()
        self.household = None
        mobile = config.get("mobile_household", False)
        if type(mobile) is not bool or (mobile and not self.depth):
            raise ValueError("RoboCasa mobile household mode requires calibrated RGB-D")
        if mobile:
            self.capabilities |= HOUSEHOLD_TOOLS
            self.embodiment = {
                "name": "robocasa-pandaomron",
                "arms": ["right"],
                "frames": ["world"],
                "gripper_width_m": [0.0, 0.08],
                "cameras": list(CAMERAS),
            }
            self.household = MobileHousehold(
                observe=self.observe,
                base_pose=self._mobile_base,
                end_effector=self._mobile_position,
                grip_width=self._mobile_width,
                move_arm=self._ee,
                move_base=self._base,
                gripper=self._gripper,
                arm_name=self._mobile_arm,
                open_width=0.08,
                check_waypoint=self._ticks.check_waypoint,
            )

    @property
    def backend_features(self):
        return self._ticks.features(self.household is not None)

    def reset(self, case):
        task, split = case["task_id"], case["split"]
        if split not in {"pretrain", "target"}:
            raise ValueError(f"Unsupported RoboCasa kitchen split {split!r}")
        tasks = self.registry.ATOMIC_TASK_DATASETS | self.registry.COMPOSITE_TASK_DATASETS
        if task not in tasks:
            raise ValueError(f"Unknown RoboCasa task {task!r}")
        key = task, split
        if key != self.key:
            self._close_env()
            self.env = self.gym.make(f"robocasa/{task}", split=split, camera_depths=self.depth)
            self.key = key
        self.horizon = int(tasks[task]["horizon"])
        self.raw, _ = self.env.reset(seed=int(case["seed"]))
        self._steps = 0
        self._grip = 0.0
        self._held = False
        self._held_visual = None
        if self.rldx is not None:
            self.rldx.reset()
        self._success = self._terminated = self._truncated = False
        if self.household is not None:
            self.household.reset()
            sim = self.native.sim
            self.case_identity = {
                "reset_sha256": state_digest(
                    sim.data.qpos, sim.data.qvel, sim.model.body_pos, sim.model.body_quat, sim.model.geom_size
                )
            }
            self._record_tick()
        return self.observe()

    @property
    def native(self):
        return self.env.unwrapped.env

    def _state(self, key):
        return np.asarray(self.raw[f"state.{key}"], dtype=np.float64)

    def observe(self):
        cameras = {}
        for name in CAMERAS:
            key = f"video.{name}"
            rgb = np.asarray(self.raw[key])
            frame = {"rgb": rgb}
            if self.depth:
                depth = np.asarray(self.raw[f"{key}_depth"])
                frame.update(
                    depth=self.camera_utils.get_real_depth_map(self.native.sim, depth[..., 0]),
                    intrinsics=self.camera_utils.get_camera_intrinsic_matrix(self.native.sim, name, *rgb.shape[:2]),
                    camera_to_world=self.camera_utils.get_camera_extrinsic_matrix(self.native.sim, name),
                )
            cameras[name] = frame
        observation = {
            "instruction": self.raw["annotation.human.task_description"],
            "proprio": np.concatenate([self._state(name) for name in _PROPRIO]).astype(np.float32),
            "cameras": cameras,
        }
        if self.household is not None:
            base, yaw = self._mobile_base()
            right = self._mobile_readings()
            observation.update(
                robot={"right": right, "arm": dict(right)},
                objects=self.household.relations,
                base_pose={"position": base.tolist(), "yaw_rad": yaw, "frame": "world"},
            )
        return observation

    def _mobile_arm(self, args):
        self._arm(args)
        return "right"

    def _mobile_base(self):
        from scipy.spatial.transform import Rotation

        yaw = Rotation.from_quat(self._state("base_rotation")).as_euler("xyz")[2]
        # The pinned Omron model measures the raised arm mount. The chassis is 20 cm behind it.
        mount = self._state("base_position")
        chassis = np.r_[mount[:2], 0.0] + yaw_matrix(yaw) @ [-0.20, 0.0, 0.0]
        return chassis, float(yaw)

    def _mobile_pose(self):
        from scipy.spatial.transform import Rotation

        base = Rotation.from_quat(self._state("base_rotation"))
        eef = Rotation.from_quat(self._state("end_effector_rotation_relative"))
        position = self._state("base_position") + base.apply(self._state("end_effector_position_relative"))
        return position, (base * eef).as_quat()

    def _mobile_position(self, _arm):
        return self._mobile_pose()[0]

    def _mobile_width(self, _arm):
        return float(np.sum(np.abs(self._state("gripper_qpos"))))

    def _mobile_readings(self):
        position, quat = self._mobile_pose()
        width = self._mobile_width("right")
        result = {
            "ee_pose_wxyz": np.r_[position, quat[3], quat[:3]].tolist(),
            "gripper_width_m": width,
            "gripper_open": width > 0.065,
            "open_width_m": 0.08,
            "frame": "world",
        }
        if held := self.household.held_ref("right"):
            result["held_ref"] = held
            result["observed_lift_ref"] = held
        elif self.household.verified_empty("right"):
            result["in_contact"] = False
        return result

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
            robot["controller_action"] = action.tolist()
        frequency = float(self.native.control_freq)
        self._ticks.recorder(
            self._steps,
            self._steps / frequency,
            {"right": robot},
            None,
            lambda: {name: self.raw[f"video.{name}"] for name in CAMERAS},
        )

    def score(self):
        return {
            "success": self._success,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "controls": self._steps,
        }

    def step_native(self, action):
        """Step one official 12D action, including native success and the task horizon."""
        if self._terminated or self._truncated:
            raise RuntimeError("RoboCasa episode is already finished")
        action = _vector(action, 12)
        if np.any(np.abs(action) > 1):
            raise ValueError("RoboCasa native action is outside [-1, 1]")
        self._ticks.before_tick()
        self._ticks.check_measured(self.household)
        self.raw, _, terminated, truncated, info = self.env.step(self.codec(action))
        self._steps += 1
        self._grip = float(action[6])
        self._success = bool(info["success"])
        self._terminated = bool(terminated or self._success)
        self._truncated = bool(not self._terminated and (truncated or self._steps >= self.horizon))
        if self.rldx is not None:
            self.rldx.record(self.raw)
        self._record_tick(action)
        self._ticks.check_measured(self.household)

    def _available(self, limit):
        return self._steps < limit and not (self._terminated or self._truncated)

    def _control(self):
        action = np.zeros(12, dtype=np.float32)
        action[6] = self._grip
        return action

    def _part(self, name):
        return self.native.robots[0].composite_controller.part_controllers[name]

    def _arm(self, args):
        if args.get("arm", "arm") not in {"arm", "right"}:
            raise ValueError("PandaOmron only has a right arm")

    def _ee(self, args, limit):
        from scipy.spatial.transform import Rotation

        self._arm(args)
        base = Rotation.from_quat(self._state("base_rotation"))
        position = _vector(args["position"], 3)
        rotation = args.get("rotation")
        if rotation is not None:
            rotation = _vector(rotation, 3)
        frame = args.get("frame", "world")
        mode = args.get("mode", "absolute")
        if frame == "world":
            position = base.inv().apply(position - self._state("base_position") if mode == "absolute" else position)
            if rotation is not None:
                if mode == "absolute":
                    rotation = (base.inv() * Rotation.from_rotvec(rotation)).as_rotvec()
                else:
                    rotation = base.inv().apply(rotation)
        elif frame != "base":
            raise ValueError(f"Unsupported RoboCasa tool frame {frame!r}")
        current_rotation = Rotation.from_quat(self._state("end_effector_rotation_relative"))
        desired_rotation = current_rotation if rotation is None else Rotation.from_rotvec(rotation)
        if mode == "delta":
            position = position + self._state("end_effector_position_relative")
            if rotation is not None:
                desired_rotation = desired_rotation * current_rotation
        elif mode != "absolute":
            raise ValueError(f"Unknown ee_move mode {mode!r}")
        controller = self._part("right")
        while True:
            error = position - self._state("end_effector_position_relative")
            current_rotation = Rotation.from_quat(self._state("end_effector_rotation_relative"))
            angle = (desired_rotation * current_rotation.inv()).as_rotvec()
            if np.linalg.norm(error) <= 0.015 and np.linalg.norm(angle) <= 0.12:
                return True
            if not self._available(limit):
                return False
            action = self._control()
            action[:6] = _scale_input(controller, np.r_[0.6 * error, 0.6 * angle])
            self.step_native(action)

    def _gripper(self, args, limit):
        self._arm(args)
        width = float(args["width_m"])
        if not isfinite(width) or not 0 <= width <= 0.08:
            raise ValueError("Panda gripper width must be in [0, 0.08] m")
        action = self._control()
        action[6] = float(width < 0.04)
        for _ in range(8):
            if not self._available(limit):
                break
            self.step_native(action)
        gap = float(np.sum(np.abs(self._state("gripper_qpos"))))
        return abs(width - gap) <= 0.025

    def _base(self, args, limit):
        from scipy.spatial.transform import Rotation

        offset = _vector([args["forward_m"], args["lateral_m"], args["yaw_rad"]], 3)
        initial_yaw = Rotation.from_quat(self._state("base_rotation")).as_euler("xyz")[2]
        desired_position = self._state("base_position") + Rotation.from_euler("z", initial_yaw).apply([*offset[:2], 0])
        desired_yaw = initial_yaw + offset[2]
        controller = self._part("base")
        while True:
            yaw = Rotation.from_quat(self._state("base_rotation")).as_euler("xyz")[2]
            error = Rotation.from_euler("z", -yaw).apply(desired_position - self._state("base_position"))[:2]
            heading_error = (desired_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(error) <= 0.025 and abs(heading_error) <= 0.035:
                return True
            if not self._available(limit):
                return False
            action = self._control()
            action[7:10] = _scale_input(controller, np.clip(np.r_[2 * error, 2 * heading_error], -0.35, 0.35))
            action[11] = 1
            self.step_native(action)

    def _torso(self, args, limit):
        controller = self._part("torso")
        controller.update(force=True)
        target = float(controller.joint_pos[0]) + float(args["delta_m"])
        while True:
            controller.update(force=True)
            delta = target - float(controller.joint_pos[0])
            if abs(delta) <= 0.01:
                return True
            if not self._available(limit):
                return False
            action = self._control()
            action[10] = _scale_input(controller, np.array([0.6 * delta]))[0]
            self.step_native(action)

    def _tracked_position(self, target, before):
        """Verify post-motion displacement by RGB patch matching and current depth."""
        import cv2

        name = target.get("camera")
        pixel = target.get("pixel")
        if name not in before or pixel is None:
            return None
        current = self.observe()["cameras"][name]
        image = before[name]["rgb"]
        x, y = np.rint(_vector(pixel, 2)).astype(int)
        radius = 5
        if not (radius <= x < image.shape[1] - radius and radius <= y < image.shape[0] - radius):
            return None
        patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
        if float(np.std(patch.astype(np.float32).mean(axis=-1))) < 8:
            return None
        response = cv2.matchTemplate(current["rgb"], patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, top_left = cv2.minMaxLoc(response)
        px, py = (int(v) + radius for v in top_left)
        depth = float(current["depth"][py, px])
        if score < 0.82 or not isfinite(depth) or depth <= 0:
            return None
        ray = np.linalg.solve(current["intrinsics"], np.array([px, py, 1.0])) * depth
        return (current["camera_to_world"] @ np.r_[ray, 1.0])[:3]

    def _target_moved(self, target, before, expected, tolerance=0.045):
        measured = self._tracked_position(target, before)
        return measured is not None and bool(np.linalg.norm(measured - expected) <= tolerance)

    def _manipulate(self, name, args, limit):
        target = args["target"]
        if target.get("frame", "world") != "world":
            raise ValueError("Ground RoboCasa contact targets in world coordinates")
        arm = args.get("arm", "right")
        point = _vector(target["position"], 3)
        before = self.observe()["cameras"]
        above = np.array([0, 0, 0.09])

        def move(position):
            return self._ee({"arm": arm, "position": position}, limit)

        if name == "grasp":
            self._held = False
            self._held_visual = None
            self._gripper({"arm": arm, "width_m": 0.08}, limit)
            if not (move(point + above) and move(point)):
                return False
            self._gripper({"arm": arm, "width_m": 0.0}, limit)
            gap = float(np.sum(np.abs(self._state("gripper_qpos"))))
            self._held = bool(gap > 0.006 and move(point + above) and self._target_moved(target, before, point + above))
            if self._held:
                self._held_visual = (target, before)
            return self._held
        if name == "place":
            if not self._held or not (move(point + above) and move(point + above / 4)):
                return False
            released = self._gripper({"arm": arm, "width_m": 0.08}, limit)
            self._held = False
            source, old_views = self._held_visual
            self._held_visual = None
            return (
                released
                and move(point + above)
                and self._target_moved(source, old_views, point + above / 4, tolerance=0.07)
            )
        direction = _vector(args["direction"], 3)
        distance = float(args["distance_m"])
        if not np.linalg.norm(direction) or not 0 < distance <= 0.35:
            raise ValueError("The contact displacement must be in (0, 0.35] m with a nonzero direction")
        delta = direction / np.linalg.norm(direction) * distance
        if not (move(point + above) and move(point)):
            return False
        if name == "open":
            self._gripper({"arm": arm, "width_m": 0.0}, limit)
        moved = move(point + delta)
        if name == "open":
            self._gripper({"arm": arm, "width_m": 0.08}, limit)
        return moved and self._target_moved(target, before, point + delta)

    def execute(self, name, args, *, max_controls):
        if name not in self.capabilities:
            return _format_result("failed", 0, "unsupported_tool")
        started = self._steps
        limit = started + max_controls
        if max_controls <= 0:
            return _format_result("failed", 0, "control_budget")
        motion = {"ee_move": self._ee, "gripper_set": self._gripper, "base_move": self._base, "torso_move": self._torso}
        try:
            if self.household is not None and name in HOUSEHOLD_TOOLS:
                reason, evidence = self.household.execute(name, args, limit)
                return _format_result("failed" if reason else "ok", self._steps - started, reason, **evidence)
            if self.household is not None:
                self.household.invalidate_contact_evidence()
            if name in motion:
                ok = motion[name](args, limit)
            elif name in CONTACT:
                ok = self._manipulate(name, args, limit)
            else:
                horizon = min(max_controls, int(args.get("max_controls", max_controls)))
                if self.rldx is not None:
                    self.rldx.begin(self.raw, args["subgoal"])
                for _ in range(horizon):
                    if not self._available(limit):
                        break
                    action = self.vla(self.observe(), args["subgoal"]) if self.rldx is None else self.rldx.next_action()
                    self.step_native(action)
                controls = self._steps - started
                if controls == 0:
                    return _format_result("failed", 0, "native_boundary")
                return _format_result("ok", controls, attempted_controls=controls)
        except ControlAbort as error:
            return _format_result("failed", self._steps - started, str(error))
        except ValueError:
            if self._steps == started:
                raise
            return _format_result("failed", self._steps - started, "controller_rejected_during_execution")
        if ok:
            return _format_result("ok", self._steps - started)
        return _format_result("failed", self._steps - started, "postcondition_unverified")

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        return self._ticks.bounded(self.execute, name, args, max_controls=max_controls, envelope=envelope, lease=lease)

    def _close_env(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.key = None

    def close(self):
        try:
            self._close_env()
        finally:
            if self.rldx is not None:
                self.rldx.close()


def build(config):
    try:
        gym = import_module("gymnasium")
        casa = import_module("robocasa")
        suite = import_module("robosuite")
        mujoco = import_module("mujoco")
        import_module("robocasa.wrappers.gym_wrapper")
        codec = import_module("robocasa.utils.env_utils").convert_action
        camera_utils = import_module("robosuite.utils.camera_utils")
        registry = import_module("robocasa.utils.dataset_registry")
    except ImportError as error:
        raise RuntimeError("RoboCasa365 needs its pinned RoboCasa and RoboSuite runtime") from error
    if mujoco.__version__ != MUJOCO_VERSION:
        raise ValueError(f"RoboCasa needs MuJoCo {MUJOCO_VERSION}, found {mujoco.__version__}")
    identity = {
        "robocasa": loaded_checkout(casa, ROBOCASA_REVISION, "robocasa", config.get("source_root")),
        "robosuite": loaded_checkout(suite, ROBOSUITE_REVISION, "robosuite", config.get("robosuite_root")),
        "gymnasium": gym.__version__,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    adapter = RoboCasaAdapter(config, gym=gym, codec=codec, camera_utils=camera_utils, registry=registry)
    adapter.identity = identity
    if adapter.rldx is not None:
        adapter.identity["vla"] = adapter.rldx.identity
    return adapter
