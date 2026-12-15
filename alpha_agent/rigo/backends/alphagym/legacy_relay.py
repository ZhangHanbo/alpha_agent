"""Dual-Franka tool adapter and a separate privileged training teacher."""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import hashlib
import math
import subprocess

import numpy as np

from ...core.errors import ControlAbort
from ...core.provenance import git_text

PIN = "49a906c440500cedfa97f3fe6a7abb1f5718259a"
OVERHEAD = "base_0_rgb"
ARMS = ("left", "right")
_SUPERVISOR_DECISIONS = {"SAFETY_REJECT", "ACTION_SCALED", "JOINT_LIMIT_CLIPPED"}


class ToolFailure(Exception):
    """A bounded control attempt with a policy-visible outcome."""


def build(config):
    import alpha_gym
    import pybullet_data

    source = Path(alpha_gym.__file__).resolve().parents[1]
    configured = config.get("source_root")
    if configured and Path(configured).expanduser().resolve() != source:
        raise ValueError(f"AlphaGym was imported from {source}, not the configured source root")
    try:
        revision = git_text(source, "rev-parse", "HEAD")
        clean = not git_text(source, "status", "--porcelain", "--", "alpha_gym")
    except subprocess.CalledProcessError as exc:
        raise ValueError("Run the adapter with a pinned AlphaGym source checkout on PYTHONPATH") from exc
    if revision != PIN or not clean:
        raise ValueError(f"AlphaGym requires clean source at {PIN}")
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf"
    identity = {
        "commit": revision,
        "pybullet": version("pybullet"),
        "numpy": version("numpy"),
        "panda_urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
    }
    low_level_contact = config.get("low_level_contact", False)
    if type(low_level_contact) is not bool:
        raise ValueError("AlphaGym low_level_contact must be Boolean")
    relay_guidance = config.get("relay_guidance", False)
    if type(relay_guidance) is not bool:
        raise ValueError("AlphaGym relay_guidance must be Boolean")
    return AlphaGym(identity, low_level_contact=low_level_contact, relay_guidance=relay_guidance)


def _array(values, size):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ToolFailure(f"expected_{size}_finite_coordinates")
    return array


def _pixel(camera, position):
    optical = np.linalg.solve(camera["camera_to_world"], [*position, 1.0])[:3]
    if optical[2] <= 0:
        raise ToolFailure("point_behind_camera")
    uv = camera["intrinsics"] @ optical
    return (uv[:2] / uv[2]).tolist()


def _points(camera, rows, cols):
    rays = np.linalg.solve(camera["intrinsics"], np.stack((cols, rows, np.ones_like(cols))))
    optical = rays * camera["depth"][rows, cols]
    transform = camera["camera_to_world"]
    return (transform[:3, :3] @ optical).T + transform[:3, 3]


def _region(camera, pixel, radius):
    u, v = pixel
    height, width = camera["depth"].shape
    rows, cols = np.mgrid[
        max(0, v - radius) : min(height, v + radius + 1), max(0, u - radius) : min(width, u + radius + 1)
    ]
    return rows.ravel(), cols.ravel()


class AlphaGym:
    capabilities = frozenset({"ee_move", "gripper_set", "grasp", "place"})
    control_horizon = 1600

    def __init__(self, identity, *, low_level_contact=False, relay_guidance=False):
        self.identity = identity
        self.low_level_contact = low_level_contact
        self.relay_guidance = relay_guidance
        self.env = None
        self.task = None
        self._supervisor_interventions = None
        self._legacy_recorder = None
        self._legacy_tick_guard = None
        self._teacher = None

    def reset(self, case):
        from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
        from alpha_gym.benchmarks.causal_dual_franka.motion import PoseMotionController
        from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
        from alpha_gym.benchmarks.causal_dual_franka.scene import make_scene_spec

        self.close()
        self._teacher = None
        direction = case.get("direction", "left_to_right")
        condition = case.get("condition", "nominal")
        if condition not in {"nominal", "forced_miss"}:
            raise ValueError(f"Unknown AlphaGym condition {condition!r}")
        seed = case["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("AlphaGym seed must be a nonnegative integer")
        scene = make_scene_spec(seed)
        self.task = make_cross_table_task(scene, direction=direction)
        self.env = CausalDualFrankaEnv(scene=scene, gui=False)
        try:
            self.env.reset(options={"task": self.task})
            # The benchmark primes contact permission with the scored object. The
            # policy controls inherit permission only from an observed target ray.
            for arm in ARMS:
                self.env.supervisor.set_allowed_contact(arm, None)
            self.motion = PoseMotionController(
                self.env,
                capture=lambda _: None,
                set_phase=lambda _: None,
                task_getter=lambda: None,
                object_pose=self._unavailable_truth,
                handover_strategy="table",
            )
            self._force_miss = condition == "forced_miss"
            self._miss_injected = False
            self._donor = ARMS[direction == "right_to_left"]
            self._held = {}
            self._cached = None
            self._last_native = None
            self.env.add_step_listener(self._step_record)
            self._record_legacy()
            return self.observe()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _unavailable_truth():
        raise RuntimeError("The policy controller has no task-object pose")

    def set_recorder(self, recorder):
        self._legacy_recorder = recorder

    def set_tick_guard(self, guard):
        self._legacy_tick_guard = guard

    def _record_legacy(self, interventions=()):
        if self._legacy_recorder is None:
            return
        world = self.env.world
        contacts = {body for contact in self.env.contacts() for body in (contact.body_a, contact.body_b)}
        robot = {}
        for arm in ARMS:
            state = self.env.robot_state(arm)
            robot[arm] = {
                "qpos": state.qpos,
                "qvel": state.qvel,
                "ee_pose_wxyz": state.ee_pose_wxyz,
                "gripper_width_m": state.gripper_width_m,
                "in_contact": arm in contacts,
                "target_qpos": world.robots[arm].target_qpos,
            }
        objects = {name: {"pose_wxyz": self.env.entity_state(name).pose_wxyz} for name in world.object_names}
        self._legacy_recorder(
            self.control_step,
            self.control_step / world.config.physics.control_hz,
            robot,
            objects,
            lambda: {name: self._camera(name) for name in world.CAMERA_NAMES},
            interventions=interventions,
        )

    def _step_record(self, result):
        self._last_native = result
        self._cached = None
        interventions = self._supervisor_interventions
        supervisor = result.info.get("supervisor")
        recorded = []
        if supervisor is not None:
            scale = float(supervisor["executed_scale"])
            if 0 <= scale <= 1:
                for event in supervisor["safety_events"]:
                    code = event["code"]
                    if code in _SUPERVISOR_DECISIONS:
                        recorded.append({"code": code, "executed_scale": scale})
                        if interventions is not None:
                            interventions[code] = min(scale, interventions.get(code, scale))
        self._record_legacy(recorded)
        if self._legacy_tick_guard is not None:
            self._legacy_tick_guard()

    @property
    def control_step(self):
        return self.env.world.control_step

    def _camera(self, name):
        frame = self.env.render(name)
        if name != OVERHEAD:
            # Native wrists are equidistant fisheye cameras. Their remapped
            # depth is not a pinhole observation and is not exposed as one.
            return {"rgb": frame.rgb.copy()}
        optical_to_opengl = np.diag([1.0, -1.0, -1.0, 1.0])
        return {
            "rgb": frame.rgb.copy(),
            "depth": frame.depth_m.copy(),
            "intrinsics": frame.intrinsics.copy(),
            "camera_to_world": frame.extrinsics_world_from_camera @ optical_to_opengl,
        }

    def observe(self):
        if self._cached is None:
            states = {arm: self.env.robot_state(arm) for arm in ARMS}
            cameras = {name: self._camera(name) for name in self.env.world.CAMERA_NAMES}
            instruction = self.task.instruction
            if self.relay_guidance:
                camera = cameras[OVERHEAD]
                relay = np.rint(_pixel(camera, (0.0, -0.08, 0.0))).astype(int).tolist()
                goal = np.rint(_pixel(camera, (*self.task.target_position[:2], 0.0))).astype(int).tolist()
                instruction += (
                    "\nUse a two-arm tabletop relay. Park the receiving arm before the first grasp and the donating arm "
                    "after it releases the block at the center. Park the left or right arm at world position "
                    f"[-0.46, -0.04, 0.39] or [0.46, -0.04, 0.39], respectively. Use camera {OVERHEAD}: "
                    f"the relay landing pixel is {relay} and the final goal pixel is {goal}. "
                    "Find the requested block in the current image after every release or failed grasp."
                )
            self._cached = {
                "instruction": instruction,
                "proprio": np.concatenate([np.r_[state.qpos, state.gripper_width_m] for state in states.values()]),
                "robot": {
                    arm: {"ee_pose_wxyz": state.ee_pose_wxyz.tolist(), "gripper_width_m": state.gripper_width_m}
                    for arm, state in states.items()
                },
                "cameras": cameras,
            }
        return self._cached

    def score(self):
        succeeded = bool(self.env._success())
        safety = bool(self._last_native and self._last_native.info.get("safety_violation"))
        truncated = self.control_step >= self.control_horizon
        return {
            "success": succeeded,
            "terminated": succeeded or safety,
            "truncated": truncated,
            "safety_violation": safety,
            "control_steps": self.control_step,
            "forced_miss": self._miss_injected,
        }

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.task = None
            self._cached = None

    def execute(self, name, args, *, max_controls):
        from alpha_gym.benchmarks.causal_dual_franka.env import EpisodeBoundaryError
        from alpha_gym.benchmarks.causal_dual_franka.errors import ExpertFailure

        start = self.control_step
        if name not in self.capabilities:
            return {"status": "failed", "controls": 0, "reason": "unsupported_tool"}
        arm = args.get("arm", "left")
        if arm not in ARMS:
            return {"status": "failed", "controls": 0, "reason": "unknown_arm"}
        score = self.score()
        if type(max_controls) is not int or max_controls < 1 or score["terminated"] or score["truncated"]:
            return {"status": "failed", "controls": 0, "reason": "control_budget"}
        self._stop = min(start + max_controls, self.control_horizon)
        self._supervisor_interventions = interventions = {}
        evidence = None
        reason = None
        try:
            if self._legacy_tick_guard is not None:
                self._legacy_tick_guard()
            evidence = getattr(self, f"_{name}")(arm, args)
        except ControlAbort as exc:
            reason = str(exc)
        except EpisodeBoundaryError as exc:
            if exc.code != "EPISODE_COMPLETE":
                reason = "control_budget" if exc.code == "TIME_LIMIT" else "motion_blocked"
        except ExpertFailure as exc:
            # Native diagnostic strings may include hidden collider names.
            reason = {"SAFETY_REJECT": "motion_blocked", "TRACKING_TIMEOUT": "tracking_timeout"}.get(
                exc.code, "motion_failed"
            )
            if exc.code == "TRACKING_TIMEOUT" and self.control_step >= self._stop:
                reason = "control_budget"
        except ToolFailure as exc:
            reason = str(exc)
        finally:
            self._supervisor_interventions = None
            if arm not in self._held:
                self.env.supervisor.set_allowed_contact(arm, None)
            self.motion.set_gripper_force_scale(arm, 1.0)
        result = {"status": "ok" if reason is None else "failed", "controls": self.control_step - start}
        if reason is not None:
            result["reason"] = reason
        if interventions:
            evidence = {
                **(evidence or {}),
                "supervisor_interventions": [
                    {"code": code, "executed_scale": scale} for code, scale in interventions.items()
                ],
            }
        if evidence is not None:
            result["evidence"] = evidence
        return result

    def _remaining(self):
        remaining = self._stop - self.control_step
        if remaining <= 0:
            raise ToolFailure("control_budget")
        return remaining

    def _pose(self, arm):
        return self.env.robot_state(arm).ee_pose_wxyz.copy()

    def _move(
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

    def _hold(self, arm, width, ticks):
        budget = min(ticks, self._remaining())
        self.motion.hold_width(arm, width, phase="tool_gripper", steps=budget, gripper_only=True)
        if ticks > budget:
            raise ToolFailure("control_budget")

    def _ee_move(self, arm, args):
        from alpha_gym.simulations.pybullet.action import quat_multiply_wxyz, rotvec_to_quat_wxyz

        frame = args.get("frame", "world")
        mode = args.get("mode", "absolute")
        if frame != "world" or mode not in {"absolute", "delta"}:
            raise ToolFailure("unsupported_motion_frame_or_mode")
        pose = self._pose(arm)
        goal = _array(args["position"], 3)
        rotation = args.get("rotation")
        orientation = pose[3:] if rotation is None else rotvec_to_quat_wxyz(_array(rotation, 3))
        if mode == "delta":
            goal = pose[:3] + goal
            if rotation is not None:
                orientation = quat_multiply_wxyz(orientation, pose[3:])
        if not (np.abs(goal[:2]) <= [0.75, 0.65]).all() or not 0.025 <= goal[2] <= 0.7:
            raise ToolFailure("outside_workspace")
        tolerance = 0.004 if self.low_level_contact and goal[2] < 0.12 else 0.012
        self._move(arm, goal, orientation, self.env.world.robots[arm].target_width_m, tolerance=tolerance)
        return {"ee_pose_wxyz": self._pose(arm).tolist()}

    def _gripper_set(self, arm, args):
        width = float(args["width_m"])
        if not 0 <= width <= 0.08:
            raise ToolFailure("invalid_gripper_width")
        current = self.env.robot_state(arm).gripper_width_m
        probe = None
        if self.low_level_contact and width < current - 0.005 and arm not in self._held:
            probe = self._contact_at_gripper(arm)
        ticks = max(1, math.ceil(abs(current - width) * 260))
        self._hold(arm, width, ticks)
        if width >= 0.07:
            self._held.pop(arm, None)
        if probe and self._bilateral_contact(arm, probe["contact"]):
            self._held[arm] = probe
        achieved = self.env.robot_state(arm).gripper_width_m
        return {"gripper_width_m": achieved}

    def _contact_at_gripper(self, arm):
        position = self._pose(arm)[:3]
        camera = self.observe()["cameras"][OVERHEAD]
        pixel = np.rint(_pixel(camera, position)).astype(int)
        rows, cols = _region(camera, pixel, radius=12)
        points = _points(camera, rows, cols)
        distance = np.linalg.norm(points - position, axis=1)
        for i in np.argsort(distance)[:24]:
            if distance[i] > 0.045:
                break
            if not 0.02 <= points[i, 2] <= 0.12:
                continue
            try:
                top, _, hue, height = self._block_geometry(camera, cols[i], rows[i], points[i])
                if np.linalg.norm(top - position) > 0.035:
                    continue
                contact = self._contact_target(arm, camera, points[i])
            except ToolFailure:
                continue
            return {"contact": contact, "offset": position - top, "hue": hue, "height": height}
        return None

    def _ground(self, target):
        if target.get("frame", "world") != "world" or target.get("camera", OVERHEAD) != OVERHEAD:
            raise ToolFailure("unsupported_target_frame")
        position = _array(target["position"], 3)
        camera = self.observe()["cameras"][OVERHEAD]
        pixel = target["pixel"] if "pixel" in target else _pixel(camera, position)
        u, v = np.rint(_array(pixel, 2)).astype(int)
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
        u, v = np.rint(_pixel(camera, position)).astype(int)
        rgb = camera["rgb"]
        top, bottom = max(v - radius, 0), min(v + radius + 1, rgb.shape[0])
        left, right = max(u - radius, 0), min(u + radius + 1, rgb.shape[1])
        c = rgb[top:bottom, left:right].astype(np.int16)
        contrast = c[..., hue] - np.max(np.delete(c, hue, axis=2), axis=2)
        rows, cols = np.where(contrast > 25)
        return _points(camera, rows + top, cols + left)

    def _block_geometry(self, camera, u, v, surface):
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

    def _orientation(self, arm, yaw, positions):
        world = self.env.world
        robot = world.robots[arm]
        start = {name: runtime.arm_qpos() for name, runtime in world.robots.items()}
        candidates = []
        for turn in range(4):
            x, y, z, w = world.p.getQuaternionFromEuler((math.pi, 0, yaw + turn * math.pi / 2))
            quat = np.array([w, x, y, z])
            solutions = [robot.solve_ik(goal, quat, exhaustive=True) for goal in positions]
            valid = all(solution.valid for solution in solutions)
            endpoints = [start, *[{**start, arm: solution.qpos} for solution in solutions]]
            clear = valid and all(
                self.env.supervisor.trajectory_is_safe(a, b)[0] for a, b in zip(endpoints, endpoints[1:], strict=False)
            )
            travel = sum(np.linalg.norm(a[arm] - b[arm]) for a, b in zip(endpoints, endpoints[1:], strict=False))
            margin = min(solution.joint_margin_rad for solution in solutions)
            candidates.append(((clear, valid, margin >= 0.05, -travel, margin), quat))
        return max(candidates, key=lambda candidate: candidate[0])[1]

    def _grasp(self, arm, args):
        if arm in self._held:
            raise ToolFailure("arm_already_holds_target")
        camera, u, v, surface = self._ground(args["target"])
        top, yaw, hue, height = self._block_geometry(camera, u, v, surface)
        contact = self._contact_target(arm, camera, surface)
        point = top.copy()
        point[2] = height / 2 + float(np.clip(height / 2, 0.025, 0.032))
        high = point + [0, 0, 0.15]
        lift = point + [0, 0, 0.10]
        orientation = self._orientation(arm, yaw, (high, point, lift))
        start_pose = self._pose(arm)
        staged = start_pose[:3].copy()
        if staged[2] < 0.26:
            staged[2] = 0.28
            self._move(arm, staged, self._pose(arm)[3:], 0.08, angle=0.5)
        approach = high.copy()
        approach[2] = max(0.29, high[2])
        self._move(arm, approach, orientation, 0.08, angle=math.pi, speed=0.008)
        self._move(arm, high, orientation, 0.08, fixed=True, tolerance=0.009)
        if self._force_miss and not self._miss_injected and arm == self._donor:
            # Close in free space using native control. The same scene, budget,
            # action call, and terminal scoring apply to nominal and fault runs.
            self._hold(arm, 0, 35)
            self._miss_injected = True
            self._hold(arm, 0.08, 25)
            self._move(arm, approach, orientation, 0.08, fixed=True, angle=0.5)
            self._move(arm, staged, start_pose[3:], 0.08, fixed=True, angle=0.3, synchronize=True)
            self._move(arm, start_pose[:3], start_pose[3:], 0.08, fixed=True, angle=0.25)
            raise ToolFailure("grasp_not_verified")
        self.motion.set_gripper_force_scale(arm, 0.10)
        self._move(arm, point, orientation, 0.08, fixed=True, tolerance=0.004, angle=0.12, rate=0.35)
        self._hold(arm, 0, 35)
        if self.env.robot_state(arm).gripper_width_m < 0.015:
            self._open_and_clear(arm, high, orientation)
            raise ToolFailure("grasp_not_verified")
        self.motion.set_gripper_force_scale(arm, 1.0 if abs(top[0]) < 0.10 else 0.55)
        self._hold(arm, 0, 8)
        self._move(arm, lift, orientation, 0, fixed=True, angle=0.46, rate=0.55)
        live = self._pose(arm)[:3]
        observed = self._colored_points(self._camera(OVERHEAD), live, hue, radius=22)
        near = np.linalg.norm(observed[:, :2] - live[:2], axis=1) < 0.055
        lifted = near & (observed[:, 2] > height + 0.045) & (np.abs(observed[:, 2] - live[2]) < 0.07)
        width = self.env.robot_state(arm).gripper_width_m
        visible = np.count_nonzero(lifted) >= 4
        if width < 0.015 or not (visible or self._bilateral_contact(arm, contact)):
            self._open_and_clear(arm, high, orientation)
            raise ToolFailure("grasp_not_verified")
        # The top-view mask often hides the centre under the wrist. Preserve
        # XY alignment from the approach and measure Z from the visible lift.
        z_offset = live[2] - np.median(observed[lifted, 2]) if lifted.any() else point[2] - height
        self._held[arm] = {
            "hue": hue,
            "height": height,
            "contact": contact,
            "offset": np.r_[live[:2] - top[:2], z_offset],
        }
        return {"gripper_width_m": width, "lift_verified": True, "visual_confirmation": bool(visible)}

    def _bilateral_contact(self, arm, contact):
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
        self._hold(arm, 0.08, 25)
        self._move(arm, high, orientation, 0.08, fixed=True, angle=0.45, rate=0.55)

    def _carry(self, arm, position, orientation, *, rate=0.30):
        from alpha_gym.benchmarks.causal_dual_franka.errors import ExpertFailure

        try:
            self._move(arm, position, orientation, 0, speed=0.004, angle=0.50, ticks=130)
        except ExpertFailure as error:
            if error.code not in {"TRACKING_TIMEOUT", "SAFETY_REJECT"}:
                raise
            self._move(arm, position, orientation, 0, fixed=True, rate=rate, angle=0.50, synchronize=True)
        if self.env.robot_state(arm).gripper_width_m < 0.012:
            self._held.pop(arm, None)
            raise ToolFailure("payload_dropped")

    def _clear_after_place(self, arm, position, orientation):
        self._move(arm, position, orientation, 0.08, fixed=True, angle=0.5)

    def _place(self, arm, args):
        payload = self._held.get(arm)
        if payload is None:
            raise ToolFailure("no_verified_payload")
        _, _, _, support = self._ground(args["target"])
        if not -0.025 < support[2] < 0.025:
            raise ToolFailure("unsupported_placement_surface")
        pose = self._pose(arm)
        orientation = pose[3:]
        down = support + payload["offset"] + [0, 0, payload["height"] + 0.005]
        down[2] = max(0.035, down[2])
        height = max(0.28, pose[2])
        self._carry(arm, [*pose[:2], height], orientation)
        self._carry(arm, [*down[:2], height], orientation)
        self._carry(arm, down, orientation)
        self._hold(arm, 0.08, 30)
        self._held.pop(arm)
        retreat = self._pose(arm)[:3].copy()
        retreat[2] += 0.15
        self._move(arm, retreat, orientation, 0.08, angle=0.5)
        clear = retreat.copy()
        clear[0] += -0.11 if arm == "left" else 0.11
        self._clear_after_place(arm, clear, orientation)
        observed = self._colored_points(self._camera(OVERHEAD), support, payload["hue"], radius=25)
        near = np.linalg.norm(observed[:, :2] - support[:2], axis=1) < 0.045
        seated = near & (np.abs(observed[:, 2] - support[2] - payload["height"]) < 0.025)
        if np.count_nonzero(seated) < 4:
            raise ToolFailure("placement_not_verified")
        return {"release_verified": True}

    def oracle_act(self, observation, tools, history):
        if self._teacher is None:
            self._teacher = RelayTeacher(self)
        return self._teacher.act(observation, tools, history)

    def native_oracle(self, case=None):
        """Native expert diagnostics. The result never enters a model prompt."""
        from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert

        if case is not None:
            self.reset(case)
        if self.control_step:
            raise ValueError("Run the native expert only immediately after reset")
        if self._force_miss:
            raise ValueError("Forced misses belong to the tool adapter rather than the native expert")
        result = ClosedLoopDualFrankaExpert(self.env, handover_strategy="table").run(self.task)
        return asdict(result)


class RelayTeacher:
    """Choose commands with oracle state. Every call uses the public tool schema."""

    def __init__(self, adapter):
        self.adapter = adapter

    def act(self, observation, tools, history):
        required = {"ee_move", "grasp", "place"}
        if not required <= {tool["name"] for tool in tools}:
            raise ValueError("The relay teacher requires ee_move, grasp, and place")
        donor = self.adapter._donor
        receiver = "right" if donor == "left" else "left"
        stages = (
            ("ee_move", receiver),
            ("grasp", donor),
            ("place", donor),
            ("ee_move", donor),
            ("grasp", receiver),
            ("place", receiver),
        )
        stage = sum(row["receipt"]["status"] == "ok" for row in history)
        if stage >= len(stages):
            return None
        attempts = 0
        for row in reversed(history):
            if row["receipt"]["status"] == "ok":
                break
            attempts += 1
        if attempts >= 3:
            return None
        tool, arm = stages[stage]
        args = {"arm": arm}
        if tool == "ee_move":
            args["position"] = [-0.46 if arm == "left" else 0.46, -0.04, 0.39]
        else:
            if tool == "grasp":
                point = self.adapter.env.entity_state(self.adapter.task.object_name).pose_wxyz[:3].copy()
                point[2] += self.adapter.env.scene.half_extents_m[self.adapter.task.physical_object_id]
            elif stage == 2:
                point = [0.0, -0.08, 0.0]
            else:
                point = [*self.adapter.task.target_position[:2], 0.0]
            camera = observation["cameras"][OVERHEAD]
            pixel = np.rint(_pixel(camera, point)).astype(int).tolist()
            pixel = self._visible_pixel(camera, point, pixel, grasp=tool == "grasp")
            args["target"] = {"camera": OVERHEAD, "pixel": pixel}
        return {"id": f"turn-{len(history)}", "tool": tool, "args": args}

    def _visible_pixel(self, camera, point, pixel, *, grasp):
        u, v = pixel
        height, width = camera["depth"].shape
        rows, cols = _region(camera, pixel, radius=7)
        if not len(rows):
            return pixel
        positions = _points(camera, rows, cols)
        distance = np.linalg.norm(positions - point, axis=1)
        if grasp:
            color = self.adapter.env.scene.colors[self.adapter.task.physical_object_id]
            samples = camera["rgb"][rows, cols].astype(np.int16)
            contrast = samples[:, color] - np.max(np.delete(samples, color, axis=1), axis=1)
            distance[contrast < 25] = np.inf
        else:
            distance[np.abs(positions[:, 2] - point[2]) > 0.020] = np.inf
            if 0 <= v < height and 0 <= u < width:
                current = (cols == u) & (rows == v)
                if distance[current][0] < 0.013:
                    return pixel
        index = np.argmin(distance)
        return [int(cols[index]), int(rows[index])] if distance[index] < 0.035 else pixel


def oracle_policy(adapter):
    if hasattr(adapter, "oracle_act"):
        return adapter.oracle_act
    return RelayTeacher(adapter)
