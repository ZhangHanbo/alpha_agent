"""Route canonical Flexiv T08 skills through verified Rigo calls."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import traceback

import numpy as np

from ...core.digest import fingerprint
from ...core.errors import ControlAbort


from .common import ARMS, T08_TASK as TASK_ID

PICKS = {"plate_0": ("right", "open_tray"), "bowl_0": ("left", "open_bin"), "mug_0": ("right", "drawer")}
SCHEDULE = (
    ("PICK", "right", "plate_0"),
    ("PLACE", "right", "plate_0"),
    ("PICK", "left", "bowl_0"),
    ("PLACE", "left", "bowl_0"),
    ("OPEN", "left", "drawer"),
    ("PICK", "right", "mug_0"),
    ("PLACE", "right", "mug_0"),
    ("CLOSE", "left", "drawer"),
)
DRAWER_TRAVEL_M = 0.12


def _arguments(name, arm, target):
    if name == "PICK":
        return {"tool": "grasp", "args": {"arm": arm, "target": target}}
    if name == "PLACE":
        return {"tool": "place", "args": {"arm": arm, "target": PICKS[target][1]}}
    return {
        "tool": name.lower(),
        "args": {
            "arm": arm,
            "target": target,
            "distance_m": DRAWER_TRAVEL_M,
            "direction": [0, 1 if name == "OPEN" else -1, 0],
        },
    }


def _skill_schema(arm, targets, **extra):
    properties = {"arm": arm, "target": {"enum": list(targets)}, **extra}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _tool_overrides():
    result = {}
    for name, column in (("grasp", 0), ("place", 1)):
        choices = []
        for arm in ARMS:
            targets = [obj if column == 0 else value[1] for obj, value in PICKS.items() if value[0] == arm]
            choices.append(_skill_schema({"const": arm}, targets))
        parameters = _skill_schema({"enum": list(ARMS)}, [obj if column == 0 else v[1] for obj, v in PICKS.items()])
        result[name] = {"parameters": {**parameters, "oneOf": choices}, "named_targets": True}
    for name, state, direction in (("open", "open", 1), ("close", "closed", -1)):
        result[name] = {
            "parameters": _skill_schema(
                {"const": "left"},
                ["drawer"],
                direction={"const": [0, direction, 0]},
                distance_m={"const": DRAWER_TRAVEL_M},
            ),
            "postconditions": [{"predicate": "drawer_at", "args": {"target": "$target", "state": state}}],
            "named_targets": True,
        }
    return result


def build(config, *, identity):
    from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import assets, tamp
    from importlib.metadata import PackageNotFoundError, version

    try:
        mplib_version = version("mplib")
    except PackageNotFoundError:
        mplib_version = None
    if mplib_version != "0.1.1":
        raise ValueError("Canonical T08 requires AlphaGym's MPlib 0.1.1 runtime")
    manifest = assets.asset_manifest(root=config.get("asset_root"))
    if not all(item["available"] for item in manifest["objects"]) and not config.get("allow_fallback_assets", False):
        raise ValueError("Canonical T08 requires the audited AlphaGym object assets; see AlphaGym docs/SETUP.md")
    asset_identity = {
        row["kind"]: {
            key: sha256(Path(row[key]).read_bytes()).hexdigest() for key in ("visual_mesh", "texture") if row[key]
        }
        for row in manifest["objects"]
    }
    solver_lock = Path(tamp.__file__).with_name("pddl") / "pddlstream.lock.json"
    identity = {
        **identity,
        "mplib": "0.1.1",
        "assets_sha256": fingerprint(asset_identity),
        "fallback_assets": not all(item["available"] for item in manifest["objects"]),
        "task_solver_lock": json.loads(solver_lock.read_text()),
    }
    return T08(identity, config)


class T08:
    capabilities = frozenset({"ee_move", "gripper_set", "grasp", "place", "open", "close", "plan_task", "plan_motion"})
    tool_overrides = _tool_overrides()

    def __init__(self, identity, config):
        from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.world import (
            TabletopRearrangementWorld,
            default_rearrangement_config,
        )

        self.identity, self.config = identity, config
        self.world = self.executor = self.scratch = None
        self._guard = self._recorder = None
        self._deadline = float("inf")
        self._limit = self.horizon = int(config.get("control_horizon", 72_000))
        self._stop = False
        sim = default_rearrangement_config()
        self.embodiment = {
            "name": "dual-flexiv-r1-umi3",
            "arms": list(ARMS),
            "frames": ["world"],
            "control_hz": sim.physics.sim_hz,
            "gripper_width_m": [0, sim.gripper_max_width_m],
            "cameras": list(TabletopRearrangementWorld.CAMERA_NAMES),
        }

    def set_tick_guard(self, callback):
        self._guard = callback

    def set_recorder(self, callback):
        self._recorder = callback

    def reset(self, case):
        from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import executor, motion_planning, world

        self.close()
        seed = case["seed"]
        if type(seed) is not int or seed < 0 or case.get("task_id", TASK_ID) != TASK_ID:
            raise ValueError("Invalid T08 task or seed")
        self._held = {}
        self._stop = False
        self._limit, self._deadline = self.horizon, float("inf")
        self.scratch = TemporaryDirectory(prefix="rigo-t08-")
        try:
            # AlphaGym's constructor settles the fixed T08 scene. A second reset recreates
            # the bodies and changes contact history even when object poses look identical.
            self.world = world.TabletopRearrangementWorld(asset_root=self.config.get("asset_root"))
            self.identity["robot_model_sha256"] = self.world.model.model_sha256
            self._initial_step = self.world.physics_step
            srdf = Path(motion_planning.__file__).with_name("assets") / "r1_dual_flexiv_umi3.srdf"
            urdf = motion_planning.prepare_mplib_urdf(self.world.model.urdf_path, Path(self.scratch.name) / "r1.urdf")
            self.planners = {arm: motion_planning.SerialArmMotionPlanner(arm=arm, urdf=urdf, srdf=srdf) for arm in ARMS}
            self.executor = executor.T08PhysicalExecutor(self.world, motion_planners=self.planners)
            self.case_identity = {
                "task_id": TASK_ID,
                "seed": seed,
                "reset_sha256": self._reset_digest(),
            }
            self.world.set_physics_hooks(guard=self._tick_guard, listener=self._record)
            self._record()
            return self.observe()
        except BaseException:
            self.close()
            raise

    def _reset_digest(self):
        joints = {}
        for arm in ARMS:
            state = self.world.robot_state(arm)
            joints[arm] = {"qpos": state.qpos.tolist(), "qvel": state.qvel.tolist()}
        return fingerprint({"objects": self._objects(), "drawer": asdict(self.world.drawer_state()), "joints": joints})

    @property
    def controls(self):
        return self.world.physics_step - self._initial_step

    def _tick_guard(self):
        if self._guard:
            self._guard()
        if self.controls >= self._limit:
            raise ControlAbort("control_budget")
        if monotonic() >= self._deadline:
            raise ControlAbort("motion_lease_expired")

    def _robot(self, *, record=False):
        result = {}
        for arm in ARMS:
            state = self.world.robot_state(arm)
            held = self._held.get(arm)
            contact_targets = (held,) if record and held else () if record else self.world.task_object_body_ids
            contact = any(self.executor._robot_bilateral_contact(arm, name) for name in contact_targets)
            opened = state.gripper_width_m >= self.world.config.gripper_max_width_m - 0.01
            values = {
                "ee_pose_wxyz": state.ee_pose_wxyz,
                "gripper_width_m": state.gripper_width_m,
                "frame": "world",
                "held_ref": held if contact else None,
                "bilateral_contact": contact,
                "gripper_open": bool(opened),
            }
            if record:
                values.update(
                    qpos=state.qpos,
                    qvel=state.qvel,
                    target_qpos=self.world.model.target_qpos[arm],
                    target_gripper_normalized=self.world.model.target_gripper_normalized[arm],
                )
            result[arm] = values
        return result

    def _cameras(self):
        return {name: self.world.render(name) for name in self.embodiment["cameras"]}

    def _objects(self):
        return {
            name: {"pose_wxyz": self.world.entity_state(name).pose_wxyz.tolist()}
            for name in self.world.task_object_body_ids
        }

    def evaluator_truth(self):
        return {
            "objects": self._objects(),
            "objectives": self.world.goal_predicates(),
            "drawer": asdict(self.world.drawer_state()),
        }

    def _record(self):
        if self._recorder:
            step = self.controls
            self._recorder(
                step,
                step / self.embodiment["control_hz"],
                self._robot(record=True),
                self._objects(),
                lambda: {name: view.rgb[..., :3] for name, view in self._cameras().items()},
            )

    def observe(self):
        optical_to_opengl = np.diag([1.0, -1.0, -1.0, 1.0])
        cameras = {}
        for name, view in self._cameras().items():
            camera = {"rgb": view.rgb[..., :3]}
            if name in {"base_0_rgb", "topdown_rgb"} and view.depth_m is not None:
                camera.update(
                    depth=view.depth_m,
                    intrinsics=view.intrinsics,
                    frame="world",
                    camera_to_world=view.extrinsics_world_from_camera @ optical_to_opengl,
                )
            cameras[name] = camera
        robots = self._robot()
        drawer = self.world.drawer_state().position_m
        instruction = self.world.scene.instruction_en + " Close the drawer after placing the mug."
        return {
            "instruction": instruction,
            "cameras": cameras,
            "robot": robots,
            "fixtures": {
                "drawer": {
                    "state": "closed" if drawer <= 0.015 else "open" if drawer >= 0.115 else "ajar",
                    "position_m": drawer,
                }
            },
            "proprio": np.concatenate(
                [np.r_[robots[arm]["ee_pose_wxyz"], robots[arm]["gripper_width_m"]] for arm in ARMS]
            ),
        }

    def score(self):
        success = all(self.world.goal_predicates().values())
        return {
            "success": success,
            "terminated": success,
            "truncated": self.controls >= self.horizon and not success,
            "control_steps": self.controls,
        }

    def stop(self, mode):
        if mode != "hold":
            raise ValueError("T08 supports hold stop behavior")
        self._stop = True
        self._hold_measured()
        return {"state": "halted"}

    def _hold_measured(self):
        for arm in ARMS:
            robot = self.world.robots[arm]
            joints, width = robot.arm_qpos(), robot.gripper_width_normalized()
            robot.set_targets(joints, width)
            self.executor._arm_targets[arm] = joints.copy()
            self.executor._held_gripper[arm] = width

    def _pose_target(self, args):
        from scipy.spatial.transform import Rotation
        from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.executor import PoseTarget

        pose = self.world.robot_state(args["arm"]).ee_pose_wxyz
        position = np.asarray(args["position"], dtype=float)
        if args.get("frame", "world") != "world" or position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("invalid_motion_target")
        if args.get("mode") == "delta":
            position = pose[:3] + position
        orientation = pose[3:]
        if "rotation" in args:
            rotation = Rotation.from_rotvec(args["rotation"])
            if args.get("mode") == "delta":
                rotation = rotation * Rotation.from_quat(orientation[[1, 2, 3, 0]])
            orientation = rotation.as_quat()[[3, 0, 1, 2]]
        return PoseTarget(tuple(position), tuple(orientation))

    def plan_motion(self, name, args):
        if name != "ee_move":
            return None
        goal = self._pose_target(args)
        arm = args["arm"]
        solution = self.world.robots[arm].solve_ik(np.asarray(goal.position), np.asarray(goal.orientation_wxyz))
        if not solution.valid:
            return {"feasible": False, "reason": "no_ik"}
        start = self.world.model.movable_state()[0]
        obstacles = self.world.planning_point_cloud(
            include_names=frozenset(self.world.task_object_body_ids) - frozenset(self._held.values())
        )
        available = min(4.0, self._deadline - monotonic())
        if available <= 0:
            return {"feasible": False, "reason": "planner_deadline"}
        plan = self.planners[arm].plan_to_qpos(
            start, solution.qpos, environment_points=obstacles, planning_time_s=available
        )
        if plan.status != "Success" or not len(plan.qpos):
            return {"feasible": False, "reason": "motion_plan_unavailable"}
        return {"feasible": True, "frame": "world", "goal": list(goal.position), "joint_waypoints": plan.qpos.tolist()}

    def execute(self, name, args, *, max_controls):
        return self.execute_bounded(
            name, args, max_controls=max_controls, envelope={}, lease={"expires_monotonic": float("inf")}
        )

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        start = self.controls
        self._deadline = lease["expires_monotonic"]
        self._limit = min(self.horizon, start + max_controls)
        evidence = None
        try:
            if name in {"plan_task", "plan_motion"}:
                evidence = self._plan(name, args)
                result = {"status": "ok" if evidence.get("feasible") else "failed", "controls": 0, "evidence": evidence}
                return result
            if self._stop:
                raise ControlAbort("operator_stop")
            if {"max_speed_mps", "max_force_n"} & envelope.keys() or envelope.get("abort_conditions"):
                raise ControlAbort("unsupported_envelope")
            self._tick_guard()
            self._apply(name, args)
            reason = None
        except ControlAbort as error:
            reason = str(error)
            if self.controls > start:
                self._hold_measured()
        except subprocess.TimeoutExpired:
            reason = "planner_deadline"
        except (OSError, subprocess.CalledProcessError):
            reason = "planner_unavailable"
        except (KeyError, ValueError):
            reason = "unsupported_t08_arguments"
        except RuntimeError:
            # Keep native diagnostics in the worker log, outside the agent's receipt.
            traceback.print_exc()
            reason = "native_t08_skill_failed"
        finally:
            self._deadline, self._limit = float("inf"), self.horizon
        result = {"status": "failed" if reason else "ok", "controls": self.controls - start}
        if reason:
            result["reason"] = reason
        return result

    def _plan(self, name, args):
        if name == "plan_motion":
            return self.plan_motion("ee_move", args)
        from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.tamp import (
            _pddlstream_checkout,
            schedule_t08,
            solve_t08,
        )

        if self.controls != 0:
            return {"feasible": False, "reason": "task_planner_requires_canonical_reset"}
        checkout = _pddlstream_checkout()
        lock = self.identity["task_solver_lock"]
        for path, commit in ((checkout, lock["commit"]), (checkout / "downward", lock["downward"]["commit"])):
            head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=5).strip()
            if head != commit:
                return {"feasible": False, "reason": "task_solver_revision_mismatch"}
        remaining = self._deadline - monotonic()
        if remaining <= 0:
            return {"feasible": False, "reason": "planner_deadline"}
        runtime = min(float(self.config.get("solver_timeout_s", 60)), remaining)
        solution = solve_t08(max_time_s=runtime, subprocess_timeout_s=None if not np.isfinite(remaining) else remaining)
        return {
            "feasible": True,
            "planner": solution.planner,
            "calls": [_arguments(action.name, *action.arguments[:2]) for action in schedule_t08(solution.actions)],
        }

    def _apply(self, name, args):
        arm = args["arm"]
        if arm not in ARMS:
            raise ValueError("unknown_arm")
        if name == "grasp":
            target = args["target"]
            if PICKS[target][0] != arm or arm in self._held:
                raise ValueError("invalid_pick")
            self.executor.execute_action("PICK", (arm, target))
            self._held[arm] = target
        elif name == "place":
            held = self._held[arm]
            if PICKS[held][1] != args["target"]:
                raise ValueError("invalid_place")
            self.executor.execute_action("PLACE", (arm, held))
            del self._held[arm]
        elif name in {"open", "close"}:
            if args != _arguments(name.upper(), "left", "drawer")["args"] or arm in self._held:
                raise ValueError("invalid_drawer_actuation")
            self.executor.execute_action(name.upper(), (arm, "drawer"))
        elif name == "ee_move":
            self.executor.transit(
                arm,
                self._pose_target(args),
                action=name,
                phase="rigo",
                gripper=self.world.robots[arm].gripper_width_normalized(),
                obstacle_inclusions=frozenset(self.world.task_object_body_ids) - frozenset(self._held.values()),
            )
        elif name == "gripper_set":
            width = args["width_m"] / self.world.config.gripper_max_width_m
            if not 0 <= width <= 1 or arm in self._held:
                raise ValueError("invalid_gripper_width")
            self.executor.gripper(arm, width, action=name, phase="rigo", samples=32)
        else:
            raise ValueError("unsupported_tool")

    def oracle_act(self, observation, tools, history):
        previous = history[-1]["receipt"] if history else None
        if previous is not None and previous["status"] != "ok":
            return None
        profile = {tool["name"] for tool in tools}
        if "plan_task" in profile and not history:
            return {"tool": "plan_task", "args": {}, "intent": {"decision": "gather"}}
        offset = int(bool(history) and history[0]["call"]["tool"] == "plan_task")
        index = len(history) - offset
        if index >= len(SCHEDULE):
            return None
        if offset:
            calls = history[0]["receipt"]["evidence"]["calls"]
            action = calls[index]
        else:
            action = _arguments(*SCHEDULE[index])
        return {**action, "intent": {"decision": "execute"}}

    def close(self):
        if self.world is not None:
            self.world.close()
            self.world = None
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None
