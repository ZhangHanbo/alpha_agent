"""Shared episode mechanics for the two Franka Runtime V2 tasks."""

from dataclasses import asdict
from time import monotonic

import numpy as np

from ...core.errors import ControlAbort
from .common import ARMS, OVERHEAD, SAFE_POSITION, ToolFailure, project_pixel, vector
from .skills import FrankaSkills


_FORBIDDEN_PENETRATION_M = 1e-5
_SUPERVISOR_DECISIONS = {"SAFETY_REJECT", "ACTION_SCALED", "JOINT_LIMIT_CLIPPED"}


class FrankaRuntime:
    """Run and record a case through an injected set of Franka skills."""

    capabilities = frozenset({"ee_move", "gripper_set", "grasp", "place"})
    control_horizon = 1600
    embodiment = {
        "name": "alpha-gym-dual-franka",
        "arms": list(ARMS),
        "frames": ["world"],
        "control_hz": 20,
        "gripper_width_m": [0.0, 0.08],
        "cameras": [OVERHEAD, "left_wrist_0_rgb", "right_wrist_0_rgb"],
        "safe_poses": {arm: {"frame": "world", "position": value} for arm, value in SAFE_POSITION.items()},
    }
    tool_overrides = {"grasp": {"postconditions": ("in_contact",)}}

    def __init__(self, identity, *, low_level_contact=False, relay_guidance=False, skills=FrankaSkills):
        self.identity = identity
        self.low_level_contact = low_level_contact
        self.relay_guidance = relay_guidance
        self.env = None
        self.task = None
        self._supervisor_interventions = None
        self._recorder = None
        self._tick_guard = None
        self._lease_expiry = float("inf")
        self._skills_class = skills

    @property
    def control_limit(self):
        return self._stop

    @property
    def control_step(self):
        return self.env.world.control_step

    def camera(self, name):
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

    def instruction(self):
        return self.task.instruction

    def _raw_observation(self):
        if self._cached is None:
            states = {arm: self.env.robot_state(arm) for arm in ARMS}
            cameras = {name: self.camera(name) for name in self.env.world.CAMERA_NAMES}
            instruction = self.instruction()
            if self.relay_guidance:
                camera = cameras[OVERHEAD]
                relay = np.rint(project_pixel(camera, (0.0, -0.08, 0.0))).astype(int).tolist()
                goal = np.rint(project_pixel(camera, (*self.task.target_position[:2], 0.0))).astype(int).tolist()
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

    def pose(self, arm):
        return self.env.robot_state(arm).ee_pose_wxyz.copy()

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.task = None
            self._cached = None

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

    def set_tick_guard(self, callback):
        self._tick_guard = callback

    def set_recorder(self, callback):
        self._recorder = callback

    def start(self, case):
        condition = case.get("condition", "nominal")
        if condition not in {"nominal", "forced_miss"}:
            raise ValueError(f"Unknown AlphaGym condition {condition!r}")
        for arm in ARMS:
            self.env.supervisor.set_allowed_contact(arm, None)
        self.skills = self._skills_class(self)
        self._commands = {
            "ee_move": self.skills.ee_move,
            "gripper_set": self.skills.gripper_set,
            "grasp": self.skills.grasp,
            "place": self.skills.place,
        }
        self._force_miss = condition == "forced_miss"
        self._inject_on_next_grasp = False
        self._miss_injected = False
        self._safety_violation = False
        self._held = {}
        self._cached = self._last_native = None
        self._reset_step = self.env.world.physics_step
        self.env.add_step_listener(self._step_record)
        self._record_frame()
        return self.observe()

    def _step_record(self, result):
        self._last_native = result
        self._cached = None
        self._remember_interventions(result)
        supervisor = result.info["supervisor"]
        interventions = [
            {"code": event["code"], "executed_scale": supervisor["executed_scale"]}
            for event in supervisor["safety_events"]
            if event["code"] in _SUPERVISOR_DECISIONS
        ]
        if result.info["minimum_forbidden_distance_m"] < -_FORBIDDEN_PENETRATION_M:
            self._safety_violation = True
            interventions.append({"code": "FORBIDDEN_PENETRATION", "executed_scale": supervisor["executed_scale"]})
        self._record_frame(interventions)
        if self._safety_violation:
            if self._supervisor_interventions is not None:
                self._supervisor_interventions["FORBIDDEN_PENETRATION"] = supervisor["executed_scale"]
            raise ToolFailure("safety_violation")

    def _record_frame(self, interventions=()):
        if self._recorder is None:
            return
        world = self.env.world
        step = world.physics_step - self._reset_step
        contacts = self.env.contacts()
        robot = {}
        for arm in ARMS:
            state, runtime = self.env.robot_state(arm), world.robots[arm]
            pads = {runtime.link_name_by_index[index] for index in runtime.fingertip_link_ids}
            touching = {
                (contact.body_b, contact.link_a) if contact.body_a == arm else (contact.body_a, contact.link_b)
                for contact in contacts
                if contact.normal_force_n > 0.05
                and arm in (contact.body_a, contact.body_b)
                and contact.body_a != contact.body_b
            }
            robot[arm] = {
                "qpos": state.qpos,
                "qvel": state.qvel,
                "ee_pose_wxyz": state.ee_pose_wxyz,
                "gripper_width_m": state.gripper_width_m,
                "target_qpos": runtime.target_qpos.copy(),
                "target_gripper_width_m": runtime.target_width_m,
                "in_contact": any(link in pads for _, link in touching),
                "bilateral_contact": any(all((body, pad) in touching for pad in pads) for body, _ in touching),
            }
        objects = {name: {"pose_wxyz": self.env.entity_state(name).pose_wxyz} for name in world.object_names}
        self._recorder(
            step,
            step / self.env.config.physics.sim_hz,
            robot,
            objects,
            cameras=lambda: {name: self.env.render(name).rgb for name in world.CAMERA_NAMES},
            interventions=interventions,
        )

    def observe(self):
        raw = self._raw_observation()
        robot = {}
        for arm, state in raw["robot"].items():
            opened = state["gripper_width_m"] >= 0.07
            held = self._held.get(arm)
            contact = self.skills.bilateral_contact(arm, held["contact"]) if held else (False if opened else None)
            robot[arm] = {**state, "frame": "world", "gripper_open": opened, "bilateral_contact": contact}
            if held:
                robot[arm]["held_ref"] = f"{arm}-payload"
        return {**raw, "robot": robot}

    def _score_outcome(self, success):
        return {
            "success": success,
            "terminated": success or self._safety_violation,
            "truncated": self.control_step >= self.control_horizon,
            "safety_violation": self._safety_violation,
            "control_steps": self.control_step,
            "forced_miss": self._miss_injected,
        }

    def check_tick(self):
        if self._tick_guard:
            self._tick_guard()
        if monotonic() >= self._lease_expiry:
            raise ToolFailure("motion_lease_expired")
        if self.control_step >= self._stop:
            raise ToolFailure("control_budget")

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if {"max_speed_mps", "max_force_n"} & envelope.keys():
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        self._lease_expiry = lease["expires_monotonic"]
        try:
            return self.execute(name, args, max_controls=min(max_controls, envelope["max_controls"]))
        finally:
            self._lease_expiry = float("inf")

    def execute(self, name, args, *, max_controls):
        if name not in self.capabilities:
            return {"status": "failed", "controls": 0, "reason": "unsupported_tool"}
        arm = args.get("arm", "left")
        if arm not in ARMS:
            return {"status": "failed", "controls": 0, "reason": "unknown_arm"}
        start = self.control_step
        score = self.score()
        if type(max_controls) is not int or max_controls < 1 or score["truncated"] or score["terminated"]:
            return {"status": "failed", "controls": 0, "reason": "control_budget"}
        self._stop = min(start + max_controls, self.control_horizon)
        self._supervisor_interventions = interventions = {}
        evidence, reason = {}, None
        try:
            self.check_tick()
            evidence = self._commands[name](arm, args)
        except ToolFailure as error:
            reason = str(error)
            if reason in {"motion_lease_expired", "safety_violation"}:
                self.stop("hold")
        except ControlAbort as error:
            reason = str(error)
            self.stop("hold")
        finally:
            self._supervisor_interventions = None
            if arm not in self._held:
                self.env.supervisor.set_allowed_contact(arm, None)
            self.skills.force_scale(arm, 1.0)
        if interventions:
            evidence = {
                **evidence,
                "supervisor_interventions": [
                    {"code": code, "executed_scale": scale} for code, scale in interventions.items()
                ],
            }
        result = {"status": "ok" if reason is None else "failed", "controls": self.control_step - start}
        if reason is not None:
            result["reason"] = reason
        if evidence:
            result["evidence"] = evidence
        return result

    def inject_grasp_miss(self):
        if self.env is None or self._force_miss or self._held:
            return False
        self._force_miss = True
        self._inject_on_next_grasp = True
        return True

    def stop(self, mode):
        if mode != "hold":
            raise ValueError(f"Unknown AlphaGym stop mode {mode!r}")
        if self.env is not None:
            for robot in self.env.world.robots.values():
                robot.set_targets(robot.arm_qpos(), robot.gripper_width())
                robot.apply_motor_targets()
            self._cached = None

    def plan_motion(self, name, args):
        if name not in {"ee_move", "gripper_set", "grasp", "place"}:
            return None
        arm = args.get("arm", "left")
        if arm not in ARMS:
            return {"feasible": False, "reason": "unknown_arm"}
        if name == "ee_move":
            if args.get("frame", "world") != "world" or args.get("mode", "absolute") not in {"absolute", "delta"}:
                return {"feasible": False, "reason": "unsupported_motion_frame_or_mode"}
            goal = vector(args["position"], 3).copy()
            if args.get("mode") == "delta":
                goal += self.pose(arm)[:3]
            feasible = bool((np.abs(goal[:2]) <= [0.75, 0.65]).all() and 0.025 <= goal[2] <= 0.70)
        elif name == "gripper_set":
            return {
                "feasible": 0 <= args["width_m"] <= 0.08,
                "assessment": "gripper_width_only",
                "goal_width_m": args["width_m"],
                "native_constraints_deferred": True,
            }
        else:
            try:
                camera, u, v, goal = self.skills.ground(args["target"])
                if name == "grasp":
                    self.skills.block_geometry(camera, u, v, goal)
                    feasible = arm not in self._held
                else:
                    feasible = arm in self._held and -0.025 < goal[2] < 0.025
            except ToolFailure as error:
                return {"feasible": False, "reason": str(error)}
        return {
            "feasible": feasible,
            "frame": "world",
            "goal": goal.tolist(),
            "assessment": "workspace_only" if name == "ee_move" else "grounded_target_only",
            "native_constraints_deferred": True,
        }

    def _remember_interventions(self, result):
        interventions = self._supervisor_interventions
        supervisor = result.info.get("supervisor")
        if interventions is None or supervisor is None:
            return
        scale = float(supervisor["executed_scale"])
        if 0 <= scale <= 1:
            for event in supervisor["safety_events"]:
                code = event["code"]
                if code in _SUPERVISOR_DECISIONS:
                    interventions[code] = min(scale, interventions.get(code, scale))
