"""Drive the shared household skills through AlphaGym metric mobile actions."""

from collections.abc import Mapping
from math import isfinite, pi

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.errors import ControlAbort, InvalidCall
from .common import finite_vector, format_result
from .household import HOUSEHOLD_TOOLS, MobileHousehold
from .household_vision import yaw_matrix


MOBILE_ARMS = {"benchmark.robocasa365": ("right",), "benchmark.behavior_1k": ("left", "right")}
MOBILE_TOOLS = HOUSEHOLD_TOOLS | {"base_move", "ee_move", "gripper_set"}
_CONTRACT = "mobile_cartesian_delta/v1"


def _bound(vector, limit):
    return vector / max(1.0, np.linalg.norm(vector) / limit)


def _rotation(quat):
    return Rotation.from_quat(np.roll(quat, -1))


class MobileEpisode:
    def __init__(self, env, arms, step, clock, observe, *, ticks, navigation_observe):
        self.env = env
        self.arms = arms
        self._step = step
        self._clock = clock
        self.ticks = ticks
        spec = env.mobile_control_spec
        if not isinstance(spec, Mapping) or spec.get("contract") != _CONTRACT or set(spec.get("arms", {})) != set(arms):
            raise ValueError("AlphaGym reported an incompatible mobile-control contract")
        self.open_widths = {arm: float(spec["arms"][arm]["open_width_m"]) for arm in arms}
        if any(not 0.02 <= width <= 0.16 for width in self.open_widths.values()):
            raise ValueError("AlphaGym reported an invalid calibrated gripper width")
        self.arm_step = self._limit(spec, "arm_step_m", 0.012, 0.03)
        self.base_step = self._limit(spec, "base_step_m", 0.022, 0.05)
        self.yaw_step = self._limit(spec, "base_yaw_step_rad", 0.04, 0.10)
        self.torso = spec.get("torso")
        self.grip_targets = {arm: self.width(arm) for arm in arms}
        self.motion_error = None
        self.base()
        self.household = MobileHousehold(
            observe=observe,
            base_pose=self.base,
            end_effector=lambda arm: self.pose(arm)[:3],
            grip_width=self.width,
            move_arm=self.move_arm,
            move_base=self.move_base,
            gripper=self.gripper,
            arm_name=self.arm,
            open_width=self.open_width,
            check_waypoint=ticks.check_waypoint,
            navigation_observe=navigation_observe,
        )

    @staticmethod
    def _limit(spec, key, default, ceiling):
        value = float(spec.get(key, default))
        if not 0 < value <= ceiling:
            raise ValueError(f"AlphaGym reported an invalid {key}")
        return value

    def arm(self, args):
        name = args.get("arm", "right")
        if name == "arm" and len(self.arms) == 1:
            return self.arms[0]
        if name not in self.arms:
            raise InvalidCall("unsupported_arm")
        return name

    def open_width(self, arm):
        return self.open_widths[arm]

    def _state(self, name):
        state = self.env.robot_state(name)
        if state.get("frame") != "world":
            raise ValueError("AlphaGym mobile robot measurements must use the world frame")
        return state

    def pose(self, arm):
        pose = finite_vector(self._state(arm)["ee_pose_wxyz"], 7)
        if abs(np.linalg.norm(pose[3:]) - 1) > 0.01:
            raise ValueError("AlphaGym reported an invalid mobile end-effector quaternion")
        return pose

    def width(self, arm):
        width = float(self._state(arm)["gripper_width_m"])
        if not isfinite(width) or not -0.002 <= width <= self.open_widths[arm] + 0.004:
            raise ValueError("AlphaGym reported a gripper aperture outside its calibration")
        return float(np.clip(width, 0, self.open_widths[arm]))

    def base(self):
        state = self._state("base")
        yaw = float(state["yaw_rad"])
        if not isfinite(yaw):
            raise ValueError("AlphaGym reported an invalid measured base yaw")
        return finite_vector(state["position"], 3), yaw

    def base_to_world(self):
        state = self._state("base")
        position, yaw = self.base()
        transform = np.eye(4)
        orientation = state.get("orientation_wxyz")
        transform[:3, :3] = (
            yaw_matrix(yaw) if orientation is None else _rotation(finite_vector(orientation, 4)).as_matrix()
        )
        transform[:3, 3] = position
        return transform

    def measurements(self):
        arms = {}
        for arm in self.arms:
            width = self.width(arm)
            open_width = self.open_width(arm)
            state = {
                "ee_pose_wxyz": self.pose(arm).tolist(),
                "frame": "world",
                "gripper_width_m": width,
                "gripper_open": width >= open_width * 0.80,
                "open_width_m": open_width,
            }
            if held := self.household.held_ref(arm):
                state.update(held_ref=held, observed_lift_ref=held)
            elif self.household.verified_empty(arm):
                state["in_contact"] = False
            arms[arm] = state
        return arms

    def _available(self, limit):
        tick, finished = self._clock()
        return tick < limit and not finished

    def _tick(self, **change):
        self.ticks.before_tick()
        self.ticks.check_measured(self.household)
        try:
            action = self.env.encode_mobile_action(gripper_widths=self.grip_targets, **change)
        except ValueError as error:
            raise InvalidCall("invalid_native_mobile_action") from error
        spec = self.env.action_spec
        if (spec.low is not None and np.any(action < spec.low)) or (
            spec.high is not None and np.any(action > spec.high)
        ):
            raise InvalidCall("mobile_action_outside_native_bounds")
        self._step(action, self.ticks.deadline)
        self.ticks.check_measured(self.household)

    def move_arm(self, args, limit):
        arm = self.arm(args)
        pose = self.pose(arm)
        position = finite_vector(args["position"], 3)
        frame = args.get("frame", "world")
        mode = args.get("mode", "absolute")
        rotation = args.get("rotation")
        orientation = _rotation(pose[3:])
        if frame == "base":
            base = self.base_to_world()
            position = base[:3, :3] @ position + (base[:3, 3] if mode == "absolute" else 0)
        else:
            base = np.eye(4)
        if frame not in {"world", "base"} or mode not in {"delta", "absolute"}:
            raise InvalidCall("invalid_mobile_action_frame")
        if mode == "delta":
            position += pose[:3]
        if rotation is not None:
            target = Rotation.from_rotvec(finite_vector(rotation, 3))
            frame_rotation = Rotation.from_matrix(base[:3, :3])
            orientation = (
                frame_rotation * target
                if mode == "absolute"
                else frame_rotation * target * frame_rotation.inv() * orientation
            )
        self.ticks.check_waypoint(position)
        tolerance = args.get("position_tolerance_m", 0.018)
        best = float("inf")
        last_progress = self._clock()[0]
        while True:
            pose = self.pose(arm)
            translation = position - pose[:3]
            angles = (orientation * _rotation(pose[3:]).inv()).as_rotvec()
            distance, angle = np.linalg.norm(translation), np.linalg.norm(angles)
            if distance <= tolerance and angle <= 0.08:
                self.motion_error = None
                return True
            error = distance + 0.08 * angle
            if error < best - 0.0015:
                best, last_progress = error, self._clock()[0]
            stalled = self._clock()[0] - last_progress >= 24
            if not self._available(limit) or stalled:
                self.motion_error = {
                    "arm": arm,
                    "target_position_m": position.tolist(),
                    "measured_position_m": pose[:3].tolist(),
                    "position_error_m": float(distance),
                    "rotation_error_rad": float(angle),
                    "tracking_stalled": stalled,
                }
                return False
            next_delta = _bound(translation * 0.7, self.arm_step)
            self.ticks.check_waypoint(pose[:3] + next_delta)
            self._tick(arm=arm, translation_m=next_delta, rotation_rad=_bound(angles * 0.7, 0.08))

    def move_base(self, args, limit):
        offset = finite_vector([args["forward_m"], args["lateral_m"], args["yaw_rad"]], 3)
        base, yaw = self.base()
        target = base + yaw_matrix(yaw) @ np.r_[offset[:2], 0.0]
        heading = yaw + offset[2]
        self.ticks.check_waypoint(target, dimensions=2)
        while True:
            base, yaw = self.base()
            delta = (target - base) @ yaw_matrix(yaw)
            angle = (heading - yaw + pi) % (2 * pi) - pi
            if np.linalg.norm(delta[:2]) <= 0.022 and abs(angle) <= 0.038:
                return True
            if not self._available(limit):
                return False
            self._tick(
                base_delta=np.r_[_bound(0.8 * delta[:2], self.base_step), np.clip(angle, -self.yaw_step, self.yaw_step)]
            )

    def gripper(self, args, limit):
        arm = self.arm(args)
        target = float(args["width_m"])
        if not 0 <= target <= self.open_width(arm):
            raise InvalidCall("gripper_width_outside_calibration")
        if not self._available(limit):
            return False
        self.grip_targets[arm] = target
        previous = self.width(arm)
        stable = 0
        for tick in range(24):
            if not self._available(limit):
                break
            self._tick()
            current = self.width(arm)
            if abs(current - target) <= 0.006:
                return True
            stable = stable + 1 if abs(current - previous) <= 0.0005 else 0
            if tick >= 7 and stable >= 4:
                break
            previous = current
        return False

    def torso_height(self):
        state = self.env.robot_state("torso")
        height = float(state["height_m"])
        if state.get("frame") != "base" or not isfinite(height):
            raise ValueError("AlphaGym reported an invalid torso measurement")
        return height

    def move_torso(self, args, limit):
        if not isinstance(self.torso, Mapping):
            raise InvalidCall("unsupported_torso")
        step = self._limit(self.torso, "step_m", 0.01, 0.03)
        height = self.torso_height()
        target = height + float(args["delta_m"])
        if not self.torso["lower_m"] <= target <= self.torso["upper_m"]:
            raise InvalidCall("torso_target_outside_calibration")
        while abs(height - target) > 0.01 and self._available(limit):
            self._tick(torso_delta_m=float(np.clip(target - height, -step, step)))
            height = self.torso_height()
        self.motion_error = {"target_height_m": target, "measured_height_m": height, "frame": "base"}
        return abs(height - target) <= 0.01

    def execute(self, name, args, *, max_controls):
        start, finished = self._clock()
        if finished or max_controls <= 0:
            return format_result("failed", 0, "native_boundary" if finished else "control_budget")
        limit = start + max_controls
        self.motion_error = None
        try:
            if name in HOUSEHOLD_TOOLS:
                reason, evidence = self.household.execute(name, args, limit)
            else:
                self.household.invalidate_contact_evidence()
                move = {
                    "base_move": self.move_base,
                    "ee_move": self.move_arm,
                    "gripper_set": self.gripper,
                    "torso_move": self.move_torso,
                }[name]
                reason, evidence = (None if move(args, limit) else "motion_unverified"), {}
                if name == "torso_move" and reason is None:
                    evidence = self.motion_error
        except (ControlAbort, InvalidCall) as error:
            reason, evidence = str(error), {}
        if reason and self.motion_error is not None:
            evidence["motion_error"] = self.motion_error
        return format_result("failed" if reason else "ok", self._clock()[0] - start, reason, **evidence)
