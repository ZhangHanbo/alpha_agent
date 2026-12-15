"""Supervised control and observation-grounded manipulation for dual Franka."""

from dataclasses import replace
import math

import numpy as np

from .common import ARMS, OVERHEAD, ToolFailure, project_pixel, unproject_pixels, region, vector


class FrankaMotion:
    """Track public robot measurements through Runtime V2's supervised tick boundary."""

    def __init__(self, backend):
        self.backend = backend
        self.env = backend.env

    def set_gripper_force_scale(self, arm, scale):
        self.env.world.robots[arm].set_gripper_force_scale(scale)

    def _widths(self, arm, width):
        return {name: width if name == arm else robot.target_width_m for name, robot in self.env.world.robots.items()}

    def move_to(
        self,
        arm,
        position,
        orientation,
        *,
        width_m,
        phase,
        timeout,
        fixed_joint_servo,
        joint_rate_scale,
        position_tolerance_m,
        orientation_tolerance_rad,
        max_translation_step_m,
        synchronize_joints,
    ):
        from alpha_gym.simulations.pybullet.action import hold_action, world_rotation_delta

        del phase
        self.backend.check_tick()
        robots = self.env.world.robots
        robot = robots[arm]
        target = np.asarray(position, dtype=float)
        joints = None
        if fixed_joint_servo:
            solution = robot.solve_ik(target, orientation)
            if solution.valid:
                joints = {name: runtime.arm_qpos() for name, runtime in robots.items()}
                joints[arm] = solution.qpos
        offset = 7 * ARMS.index(arm)
        rejects = 0
        for index in range(timeout + 1):
            pose = self.backend.pose(arm)
            translation = target - pose[:3]
            rotation = world_rotation_delta(pose[3:], orientation)
            angular_error = np.linalg.norm(rotation)
            if np.linalg.norm(translation) <= position_tolerance_m and angular_error <= orientation_tolerance_rad:
                return
            if index == timeout:
                break
            self.backend.check_tick()
            widths = self._widths(arm, width_m)
            if joints is None:
                command = hold_action(**{f"{name}_width_m": value for name, value in widths.items()})
                values = command.values.copy()
                values[offset : offset + 3] = np.clip(translation, -max_translation_step_m, max_translation_step_m)
                values[offset + 3 : offset + 6] = rotation * min(1.0, 0.12 / max(angular_error, 1e-12))
                result = self.env.step(replace(command, values=values))
            else:
                waypoints = joints
                if synchronize_joints:
                    current = robot.arm_qpos()
                    delta = joints[arm] - current
                    cap = joint_rate_scale * 0.82 * robot.max_velocities / self.env.config.physics.control_hz
                    fraction = min(1.0, float(np.min(cap / np.maximum(np.abs(delta), 1e-12))))
                    waypoints = {**joints, arm: current + fraction * delta}
                result = self.env.step_joint_targets(waypoints, widths, rate_scale=joint_rate_scale)
            rejects = 0 if result.info["supervisor"]["accepted"] else rejects + 1
            if rejects == 8:
                raise ToolFailure("motion_blocked")
        raise ToolFailure(
            "control_budget" if self.backend.control_step >= self.backend.control_limit else "tracking_timeout"
        )

    def hold_width(self, arm, width, *, phase, steps, gripper_only):
        del phase, gripper_only
        joints = {name: robot.arm_qpos().copy() for name, robot in self.env.world.robots.items()}
        widths = self._widths(arm, width)
        for _ in range(steps):
            self.backend.check_tick()
            result = self.env.step_joint_targets(joints, widths)
            if not result.info["supervisor"]["accepted"]:
                raise ToolFailure("motion_blocked")


class FrankaSkills:
    """Compose the Runtime V2 motion controller with RGB-D manipulation."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.env = runtime.env
        self.motion = FrankaMotion(runtime)

    def force_scale(self, arm, scale):
        self.motion.set_gripper_force_scale(arm, scale)

    def _remaining(self):
        remaining = self.runtime.control_limit - self.runtime.control_step
        if remaining <= 0:
            raise ToolFailure("control_budget")
        return remaining

    def move(
        self,
        arm,
        position,
        orientation,
        width,
        *,
        fixed=False,
        rate=0.5,
        tolerance=0.012,
        angle=0.3,
        speed=0.012,
        ticks=180,
        synchronize=False,
    ):
        self.motion.move_to(
            arm,
            position,
            orientation,
            width_m=width,
            phase="tool_motion",
            timeout=min(ticks, self._remaining()),
            fixed_joint_servo=fixed,
            joint_rate_scale=rate,
            position_tolerance_m=tolerance,
            orientation_tolerance_rad=angle,
            max_translation_step_m=speed,
            synchronize_joints=synchronize,
        )

    def hold(self, arm, width, ticks):
        budget = min(ticks, self._remaining())
        self.motion.hold_width(arm, width, phase="tool_gripper", steps=budget, gripper_only=True)
        if ticks > budget:
            raise ToolFailure("control_budget")

    def ee_move(self, arm, args):
        from alpha_gym.simulations.pybullet.action import quat_multiply_wxyz, rotvec_to_quat_wxyz

        frame = args.get("frame", "world")
        mode = args.get("mode", "absolute")
        if frame != "world" or mode not in {"absolute", "delta"}:
            raise ToolFailure("unsupported_motion_frame_or_mode")
        pose = self.runtime.pose(arm)
        goal = vector(args["position"], 3)
        rotation = args.get("rotation")
        orientation = pose[3:] if rotation is None else rotvec_to_quat_wxyz(vector(rotation, 3))
        if mode == "delta":
            goal = pose[:3] + goal
            if rotation is not None:
                orientation = quat_multiply_wxyz(orientation, pose[3:])
        if not (np.abs(goal[:2]) <= [0.75, 0.65]).all() or not 0.025 <= goal[2] <= 0.7:
            raise ToolFailure("outside_workspace")
        tolerance = 0.004 if self.runtime.low_level_contact and goal[2] < 0.12 else 0.012
        self.move(arm, goal, orientation, self.env.world.robots[arm].target_width_m, tolerance=tolerance)
        return {"ee_pose_wxyz": self.runtime.pose(arm).tolist()}

    def gripper_set(self, arm, args):
        width = float(args["width_m"])
        if not 0 <= width <= 0.08:
            raise ToolFailure("invalid_gripper_width")
        current = self.env.robot_state(arm).gripper_width_m
        probe = None
        if self.runtime.low_level_contact and width < current - 0.005 and arm not in self.runtime._held:
            probe = self._contact_at_gripper(arm)
        ticks = max(1, math.ceil(abs(current - width) * 260))
        self.hold(arm, width, ticks)
        if width >= 0.07:
            self.runtime._held.pop(arm, None)
        if probe and self.bilateral_contact(arm, probe["contact"]):
            self.runtime._held[arm] = probe
        achieved = self.env.robot_state(arm).gripper_width_m
        return {"gripper_width_m": achieved}

    def _contact_at_gripper(self, arm):
        position = self.runtime.pose(arm)[:3]
        camera = self.runtime.observe()["cameras"][OVERHEAD]
        pixel = np.rint(project_pixel(camera, position)).astype(int)
        rows, cols = region(camera, pixel, radius=12)
        points = unproject_pixels(camera, rows, cols)
        distance = np.linalg.norm(points - position, axis=1)
        for i in np.argsort(distance)[:24]:
            if distance[i] > 0.045:
                break
            if not 0.02 <= points[i, 2] <= 0.12:
                continue
            try:
                top, _, hue, height = self.block_geometry(camera, cols[i], rows[i], points[i])
                if np.linalg.norm(top - position) > 0.035:
                    continue
                contact = self._contact_target(arm, camera, points[i])
            except ToolFailure:
                continue
            return {"contact": contact, "offset": position - top, "hue": hue, "height": height}
        return None

    def ground(self, target):
        if target.get("frame", "world") != "world" or target.get("camera", OVERHEAD) != OVERHEAD:
            raise ToolFailure("unsupported_target_frame")
        position = vector(target["position"], 3)
        camera = self.runtime.observe()["cameras"][OVERHEAD]
        pixel = target["pixel"] if "pixel" in target else project_pixel(camera, position)
        u, v = np.rint(vector(pixel, 2)).astype(int)
        depth = camera["depth"]
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            raise ToolFailure("target_outside_image")
        matrix = camera["camera_to_world"]
        ray = np.linalg.solve(camera["intrinsics"], [u, v, 1.0])
        surface = (matrix @ [*(ray * depth[v, u]), 1.0])[:3]
        if np.linalg.norm(surface - position) > 0.035:
            raise ToolFailure("target_disagrees_with_depth")
        return camera, int(u), int(v), surface

    def _contact_target(self, arm, camera, surface):
        world = self.env.world
        origin = camera["camera_to_world"][:3, 3]
        unit = (surface - origin) / np.linalg.norm(surface - origin)
        hit, _, _, point, _ = world.p.rayTest(origin, surface + unit * 0.025, physicsClientId=world.client)[0]
        if np.linalg.norm(np.asarray(point) - surface) > 0.025:
            raise ToolFailure("no_observed_contact_surface")
        name = next((name for name in world.object_names if world.object_body_id(name) == hit), None)
        if name is None:
            raise ToolFailure("no_observed_contact_surface")
        self.env.supervisor.set_allowed_contact(arm, name)
        return name

    @staticmethod
    def _colored_points(camera, position, hue, radius):
        u, v = np.rint(project_pixel(camera, position)).astype(int)
        rgb = camera["rgb"]
        top, bottom = max(v - radius, 0), min(v + radius + 1, rgb.shape[0])
        left, right = max(u - radius, 0), min(u + radius + 1, rgb.shape[1])
        c = rgb[top:bottom, left:right].astype(np.int16)
        contrast = c[..., hue] - np.max(np.delete(c, hue, axis=2), axis=2)
        rows, cols = np.where(contrast > 25)
        return unproject_pixels(camera, rows + top, cols + left)

    def block_geometry(self, camera, u, v, surface):
        hue = int(camera["rgb"][v, u].argmax())
        points = self._colored_points(camera, surface, hue, radius=24)
        nearby = np.linalg.norm(points[:, :2] - surface[:2], axis=1) < 0.065
        top = points[nearby & (np.abs(points[:, 2] - surface[2]) < 0.013)]
        if len(top) < 8 or not 0.02 <= surface[2] <= 0.12:
            raise ToolFailure("unverified_grasp_target")
        yaw_angles = np.arange(0, math.pi / 2, math.pi / 90)
        rotations = np.array([[[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]] for a in yaw_angles])
        rotated = top[:, :2] @ rotations
        lo, hi = rotated.min(axis=1), rotated.max(axis=1)
        best = np.argmin(np.prod(hi - lo, axis=1))
        center = (lo[best] + hi[best]) / 2 @ rotations[best].T
        height = float(np.median(top[:, 2]))
        return np.array([*center, height]), float(yaw_angles[best]), hue, height

    def orientation(self, arm, yaw, positions):
        world = self.env.world
        robot = world.robots[arm]
        start = {name: runtime.arm_qpos() for name, runtime in world.robots.items()}
        candidates = []
        for turn in range(4):
            x, y, z, w = world.p.getQuaternionFromEuler((math.pi, 0.0, yaw + turn * math.pi / 2))
            orientation = np.array([w, x, y, z])
            solutions = [robot.solve_ik(position, orientation) for position in positions]
            valid = all(solution.valid for solution in solutions)
            endpoints = [start, *({**start, arm: solution.qpos} for solution in solutions)]
            segments = list(zip(endpoints, endpoints[1:], strict=False))
            clear = valid and all(self.env.supervisor.trajectory_is_safe(a, b)[0] for a, b in segments)
            travel = sum(np.linalg.norm(a[arm] - b[arm]) for a, b in segments)
            margin = min(solution.joint_margin_rad for solution in solutions)
            candidates.append(((clear, valid, margin >= 0.05, -travel, margin), orientation))
        return max(candidates, key=lambda candidate: candidate[0])[1]

    def _grasp_block(self, arm, args):
        if arm in self.runtime._held:
            raise ToolFailure("arm_already_holds_target")
        camera, u, v, surface = self.ground(args["target"])
        top, yaw, hue, height = self.block_geometry(camera, u, v, surface)
        contact = self._contact_target(arm, camera, surface)
        point = top.copy()
        point[2] = height / 2 + float(np.clip(height / 2, 0.025, 0.032))
        high = point + [0, 0, 0.15]
        lift = point + [0, 0, 0.10]
        orientation = self.orientation(arm, yaw, (high, point, lift))
        start_pose = self.runtime.pose(arm)
        staged = start_pose[:3].copy()
        if staged[2] < 0.26:
            staged[2] = 0.28
            self.move(arm, staged, self.runtime.pose(arm)[3:], 0.08, angle=0.5)
        approach = high.copy()
        approach[2] = max(0.29, high[2])
        self.move(arm, approach, orientation, 0.08, angle=math.pi, speed=0.008)
        self.move(arm, high, orientation, 0.08, fixed=True, tolerance=0.009)
        if self.runtime._force_miss and not self.runtime._miss_injected and arm == self.runtime._donor:
            # Close in free space using native control. The same scene, budget,
            # action call, and terminal scoring apply to nominal and fault runs.
            self.hold(arm, 0, 35)
            self.runtime._miss_injected = True
            self.hold(arm, 0.08, 25)
            self.move(arm, approach, orientation, 0.08, fixed=True, angle=0.5)
            self.move(arm, staged, start_pose[3:], 0.08, fixed=True, angle=0.3, synchronize=True)
            self.move(arm, start_pose[:3], start_pose[3:], 0.08, fixed=True, angle=0.25)
            raise ToolFailure("grasp_not_verified")
        self.motion.set_gripper_force_scale(arm, 0.10)
        self.move(arm, point, orientation, 0.08, fixed=True, tolerance=0.004, angle=0.12, rate=0.35)
        self.hold(arm, 0, 35)
        if self.env.robot_state(arm).gripper_width_m < 0.015:
            self._open_and_clear(arm, high, orientation)
            raise ToolFailure("grasp_not_verified")
        self.motion.set_gripper_force_scale(arm, 1.0 if abs(top[0]) < 0.10 else 0.55)
        self.hold(arm, 0, 8)
        self.move(arm, lift, orientation, 0, fixed=True, angle=0.46, rate=0.55)
        live = self.runtime.pose(arm)[:3]
        observed = self._colored_points(self.runtime.camera(OVERHEAD), live, hue, radius=22)
        near = np.linalg.norm(observed[:, :2] - live[:2], axis=1) < 0.055
        lifted = near & (observed[:, 2] > height + 0.045) & (np.abs(observed[:, 2] - live[2]) < 0.07)
        width = self.env.robot_state(arm).gripper_width_m
        visible = np.count_nonzero(lifted) >= 4
        if width < 0.015 or not (visible or self.bilateral_contact(arm, contact)):
            self._open_and_clear(arm, high, orientation)
            raise ToolFailure("grasp_not_verified")
        # The top-view mask often hides the centre under the wrist. Preserve
        # XY alignment from the approach and measure Z from the visible lift.
        z_offset = live[2] - np.median(observed[lifted, 2]) if lifted.any() else point[2] - height
        self.runtime._held[arm] = {
            "hue": hue,
            "height": height,
            "contact": contact,
            "offset": np.r_[live[:2] - top[:2], z_offset],
        }
        return {"gripper_width_m": width, "lift_verified": True, "visual_confirmation": bool(visible)}

    def bilateral_contact(self, arm, contact):
        # Simulated fingertip tactile evidence for the collision body selected
        # by the observed ray. No task object or object pose is consulted.
        world = self.env.world
        robot = world.robots[arm]
        points = world.p.getContactPoints(
            bodyA=robot.body_id,
            bodyB=world.object_body_id(contact),
            physicsClientId=world.client,
        )
        touching = {point[3] for point in points if point[9] > 0.05}
        return set(robot.fingertip_link_ids) <= touching

    def _open_and_clear(self, arm, high, orientation):
        self.hold(arm, 0.08, 25)
        self.move(arm, high, orientation, 0.08, fixed=True, angle=0.45, rate=0.55)

    def carry(self, arm, position, orientation, *, rate=0.30):
        try:
            self.move(arm, position, orientation, 0, speed=0.004, angle=0.50, ticks=130)
        except ToolFailure as error:
            if str(error) not in {"tracking_timeout", "motion_blocked"}:
                raise
            self.move(arm, position, orientation, 0, fixed=True, rate=rate, angle=0.50, synchronize=True)
        if self.env.robot_state(arm).gripper_width_m < 0.012:
            self.runtime._held.pop(arm, None)
            raise ToolFailure("payload_dropped")

    def clear_after_place(self, arm, position, orientation):
        self.move(arm, position, orientation, 0.08, fixed=True, angle=0.5)

    def place(self, arm, args):
        payload = self.runtime._held.get(arm)
        if payload is None:
            raise ToolFailure("no_verified_payload")
        _, _, _, support = self.ground(args["target"])
        if not -0.025 < support[2] < 0.025:
            raise ToolFailure("unsupported_placement_surface")
        pose = self.runtime.pose(arm)
        orientation = pose[3:]
        down = support + payload["offset"] + [0, 0, payload["height"] + 0.005]
        down[2] = max(0.035, down[2])
        height = max(0.28, pose[2])
        self.carry(arm, [*pose[:2], height], orientation)
        self.carry(arm, [*down[:2], height], orientation)
        self.carry(arm, down, orientation)
        self.hold(arm, 0.08, 30)
        self.runtime._held.pop(arm)
        retreat = self.runtime.pose(arm)[:3].copy()
        retreat[2] += 0.15
        self.move(arm, retreat, orientation, 0.08, angle=0.5)
        clear = retreat.copy()
        clear[0] += -0.11 if arm == "left" else 0.11
        self.clear_after_place(arm, clear, orientation)
        observed = self._colored_points(self.runtime.camera(OVERHEAD), support, payload["hue"], radius=25)
        near = np.linalg.norm(observed[:, :2] - support[:2], axis=1) < 0.045
        seated = near & (np.abs(observed[:, 2] - support[2] - payload["height"]) < 0.025)
        if np.count_nonzero(seated) < 4:
            raise ToolFailure("placement_not_verified")
        return {"release_verified": True}

    def grasp(self, arm, args):
        donor = self.runtime._donor
        try:
            if self.runtime._inject_on_next_grasp:
                self.runtime._donor = arm
            return self._grasp_block(arm, args)
        finally:
            self.runtime._donor = donor
            if self.runtime._miss_injected:
                self.runtime._inject_on_next_grasp = False
