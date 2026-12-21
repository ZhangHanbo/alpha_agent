"""Bind Rigo's verified session to an AlphaGym public environment."""

from collections.abc import Mapping
from hashlib import sha256
from importlib.util import find_spec
from math import atan2, cos, sin
from pathlib import Path
from time import monotonic

import numpy as np

from ..core.errors import ControlAbort, InvalidCall
from ..contracts.backend import BackendFeatures
from ..core.installed import verify_installed_alphagym
from ..core.provenance import git_state, source_identity
from ..eval.catalog import COMPOSE_PROTOCOL, canonical_env
from .autolife import AutoLifeEpisode, endpoint_options, wait_for_endpoint
from .alphagym_mobile import MOBILE_ARMS, MOBILE_TOOLS, MobileEpisode
from .common import finite_vector, format_result
from .household import TickControl


_FRANKA_CARTESIAN = "dual_franka_world_delta_rotvec_width_m_v1"
_ARMS = ("left", "right")
_ARM_ACTIONS = frozenset({"ee_move", "gripper_set"})
_WORKSPACE = ((-0.75, -0.65, 0.025), (0.75, 0.65, 0.7))


def _numeric_parts(value):
    if isinstance(value, Mapping):
        for key in sorted(value):
            yield from _numeric_parts(value[key])
    else:
        array = np.asarray(value)
        if array.dtype.kind in "fiu":
            yield array.astype(np.float32).ravel()


def _camera(frame):
    public = {key: frame[key] for key in ("rgb", "intrinsics", "frame") if key in frame}
    if "extrinsics" in frame and frame.get("frame") in {"world", "base"}:
        public["camera_to_world"] = frame["extrinsics"]
    if "depth" in frame:
        depth = np.asarray(frame["depth"])
        valid = frame.get("depth_valid")
        if valid is not None:
            depth = np.where(np.asarray(valid, dtype=bool), depth, np.nan)
        public["depth"] = depth
    return public


def _multiply(left, right):
    return np.r_[
        left[0] * right[0] - left[1:] @ right[1:],
        left[0] * right[1:] + right[0] * left[1:] + np.cross(left[1:], right[1:]),
    ]


def _rotation_goal(rotation, before, delta):
    angle = np.linalg.norm(rotation)
    goal = np.r_[cos(angle / 2), rotation * (sin(angle / 2) / angle)] if angle else np.array([1.0, 0.0, 0.0, 0.0])
    return _multiply(goal, before) if delta else goal


def _rotation_error(current, goal):
    relative = _multiply(goal, current * [1, -1, -1, -1])
    if relative[0] < 0:
        relative = -relative
    size = np.linalg.norm(relative[1:])
    return relative[1:] * (2 * atan2(size, relative[0]) / size) if size else np.zeros(3)


def _options(env_id, preset, configured, case):
    options = dict(configured)
    if env_id == "dual_franka":
        if preset == "block_transfer" and "direction" in case:
            options["direction"] = case["direction"]
    elif env_id in {"robocasa365", "behavior_1k"}:
        split = case.get("native_split", case.get("split"))
        if split is not None:
            options["split"] = split
        if "instance" in case:
            options["instance"] = case["instance"]
    elif env_id == "autolife":
        options = endpoint_options(options, case.get("instance"))
    elif env_id in {"libero_pro", "libero_classic"} and options.get("init_mode", "saved") == "saved":
        instance = case.get("instance", case.get("initial_state_index"))
        if instance is not None:
            options["instance"] = instance
    return options


def cartesian_franka(env_id, task, options):
    return (
        canonical_env(env_id) == "dual_franka"
        and task in {None, "free_play", "block_transfer"}
        and options.get("control_mode", "cartesian") == "cartesian"
    )


def capabilities_for(env_id, task, options, *, mobile=False, planner=False, learned=False):
    """Static declaration shared by previews and the native environment adapter."""
    env_id = canonical_env(env_id)
    if env_id == "libero_classic":
        return _ARM_ACTIONS | ({"vla_act"} if learned else set())
    if mobile:
        return MOBILE_TOOLS | ({"torso_move"} if env_id == "robocasa365" else set())
    capabilities = frozenset({"native_step"})
    if cartesian_franka(env_id, task, options):
        capabilities |= _ARM_ACTIONS | {"plan_motion"}
    return capabilities | ({"plan_task"} if planner else set())


class AlphaGymEnvBackend:
    def __init__(
        self,
        factory,
        env_id,
        preset,
        options,
        identity,
        *,
        task_planner=None,
        cartesian_step_m=None,
        mobile_household=False,
        autolife_tools=False,
        control_limit=None,
        resolve_case=None,
    ):
        self._resolve_case = resolve_case
        env_id = canonical_env(env_id)
        self._factory, self._env_id, self._preset, self._options = factory, env_id, preset, options
        self.identity = identity
        self._franka = cartesian_franka(env_id, preset, options)
        if cartesian_step_m is not None and (
            not self._franka or type(cartesian_step_m) not in (int, float) or not 0 < cartesian_step_m <= 0.015
        ):
            raise ValueError("franka_cartesian_step_m requires Cartesian Franka and a value in (0, 0.015]")
        self._cartesian_step_m = cartesian_step_m
        if type(mobile_household) is not bool or (mobile_household and env_id not in MOBILE_ARMS):
            raise ValueError("mobile_household requires a supported AlphaGym benchmark")
        self._mobile_arms = MOBILE_ARMS[env_id] if mobile_household else ()
        self._mobile = None
        self._mobile_ticks = TickControl()
        self.capabilities = capabilities_for(
            env_id, preset, options, mobile=bool(self._mobile_arms), planner=task_planner is not None
        )
        self._autolife_tools = autolife_tools
        self._control_limit = control_limit
        self._autolife = None
        if autolife_tools:
            if (env_id, preset) != ("autolife", "mobile_push"):
                raise ValueError("AutoLife tools require the native mobile_push environment")
            self.capabilities = AutoLifeEpisode.capabilities()
        self._task_planner = task_planner
        if task_planner is not None:
            if not self._franka or preset != "block_transfer":
                raise ValueError("PDDLStream requires AlphaGym Franka Cartesian block_transfer")
        self.embodiment = {
            "name": env_id,
            "arms": list(_ARMS if self._franka else self._mobile_arms),
            "frames": ["world"] if self._franka or self._mobile_arms else [],
        }
        self.case_identity = {}
        self._env = self._guard = self._recorder = None
        self._stopped = False

    def _composition(self, case):
        if self._resolve_case is None:
            raise ValueError("Native composition requires an Alpha Gym worker with Case v2")
        task = self._preset
        options = dict(self._options)
        configured = options.pop("task_id", None)
        selected = case.get("task_id") or configured
        if (
            configured
            and selected
            and (
                not isinstance(selected, str)
                or not isinstance(configured, str)
                or selected.removeprefix("composition/") != configured.removeprefix("composition/")
            )
        ):
            raise ValueError("Conflicting composition task IDs")
        if task in ("composition", COMPOSE_PROTOCOL):
            task = selected
        if not isinstance(task, str) or not task or task == "composition":
            raise ValueError("Select an explicit composition task")
        task = task if task.startswith("composition/") else f"composition/{task}"
        if selected and selected not in {task, task.split("/", 1)[1]}:
            raise ValueError("Composition task differs from the configured task")
        indices = [source[key] for source in (case, options) for key in ("instance", "replica_index") if key in source]
        if indices and any(index != indices[0] for index in indices):
            raise ValueError("Conflicting composition instances")
        for field in ("instance", "replica_index"):
            options.pop(field, None)
        protocol = case.get("protocol_id")
        partition = case.get("partition", case.get("split"))
        if protocol:
            split = {"development": "dev", "final": "eval"}.get(partition)
            if (
                protocol != COMPOSE_PROTOCOL
                or not split
                or case.get("native_split", case.get("split")) != split
                or case.get("faults")
                or case.get("instruction")
                or not indices
                or case.get("seed") is None
            ):
                raise ValueError("Native composition requires an unmodified catalog case")
        elif self._preset == COMPOSE_PROTOCOL or partition in {"eval", "final"}:
            raise ValueError("Final composition requires the independent protocol")
        else:
            split = case.get("native_split")
        for field, expected in (("seed", case.get("seed")), ("split", split)):
            if options.pop(field, expected) != expected:
                raise ValueError(f"Conflicting composition {field}")
        resolved = self._resolve_case(
            protocol or "dual_franka",
            task=task,
            instance=indices[0] if indices else 0,
            seed=case.get("seed"),
            split=split,
            **options,
        )
        if resolved.protocol_id != protocol or (protocol and case.get("manifest_sha256") != resolved.manifest_sha256):
            raise ValueError("Composition protocol or manifest differs from the catalog")
        if partition == "train" and resolved.split != "train":
            raise ValueError("Training requires a native training program")
        return resolved

    def _open_environment(self, case, task, options):
        if self._resolve_case and case.get("seed") is not None:
            if options.get("seed", case["seed"]) != case["seed"]:
                raise ValueError("Configured seed differs from the selected case")
            options["seed"] = case["seed"]
        if self._env_id == "autolife":
            wait_for_endpoint(options.get("endpoint"), self._options.get("endpoint_wait_s", 0))
        if self._autolife_tools:
            options["cameras"] = ()
        return self._factory(self._env_id, task=task, **options)

    def reset(self, case):
        self.close()
        if self._task_planner is not None and case.get("partition", case.get("split")) != "train":
            raise ValueError("PDDLStream reset task geometry is available only on training cases")
        if not self._mobile_arms and case.get("condition", "nominal") != "nominal":
            raise ValueError("The AlphaGym environment bridge requires an explicitly supported fault-free reset")
        task = self._preset
        if self._env_id in {"libero_classic", "libero_pro", "robocasa365", "behavior_1k"}:
            if task is not None and case.get("task_id") not in {None, task}:
                raise ValueError("Configured AlphaGym benchmark task differs from the selected case")
            task = task or case.get("task_id")
        options = _options(self._env_id, task, self._options, case)
        resolved = None
        if self._env_id == "dual_franka" and (
            task in ("composition", COMPOSE_PROTOCOL) or str(task).startswith("composition/")
        ):
            resolved = self._composition(case)
            task = resolved.task_id
            self._env = self._factory(resolved)
        else:
            self._env = self._open_environment(case, task, options)
        try:
            if self._franka and (self._env.action_spec.contract, self._env.action_spec.shape) != (
                _FRANKA_CARTESIAN,
                (14,),
            ):
                raise ValueError("AlphaGym Franka action contract does not match the Cartesian tools")
            if resolved:
                spec = self._env.action_spec
                if resolved.protocol_id and (spec.contract, spec.shape, spec.frame) != (
                    "dual_franka_joint_position_width_force_v1",
                    (18,),
                    "joint",
                ):
                    raise ValueError("Composition protocol requires the 18D joint position contract")
                self._raw, self._info = self._env.reset()
                expected = {
                    "seed": resolved.seed,
                    "task_id": resolved.task_id,
                    "replica_index": resolved.instance,
                    "split": resolved.split,
                    "manifest_sha256": resolved.manifest_sha256,
                    "protocol_id": resolved.protocol_id,
                }
                if any(self._info.get(key) != value for key, value in expected.items()):
                    raise ValueError("Composition reset differs from the selected case")
            else:
                self._raw, self._info = self._env.reset(seed=case.get("seed"))
            self._physics_origin = self._info.get("physics_step", 0)
            self._controls = 0
            self._finished = (False, False)
            self._stopped = False
            self._instruction = case.get("instruction", "")
            if self._autolife_tools:
                if self._info.get("instance_id") != options.get("instance_id"):
                    raise ValueError("RemoteSim returned a different instance_id")
                self._autolife = AutoLifeEpisode(self, self._control_limit)
                self._autolife.record()
            if self._mobile_arms:
                self._mobile = MobileEpisode(
                    self._env,
                    self._mobile_arms,
                    self._step,
                    lambda: (self._controls, any(self._finished)),
                    self.observe,
                    ticks=self._mobile_ticks,
                    navigation_observe=self._observe_navigation,
                )
            public = self.observe()
            if self._mobile_arms and not any(
                camera.get("frame") == "world" and {"rgb", "depth", "intrinsics", "camera_to_world"} <= camera.keys()
                for camera in public["cameras"].values()
            ):
                raise ValueError("AlphaGym household tools require calibrated RGB-D observations")
            self._gripper_targets = {arm: float(state["gripper_width_m"]) for arm, state in public["robot"].items()}
            self.case_identity = self._reset_identity(case, task, public)
            return public
        except BaseException:
            self.close()
            raise

    def _reset_identity(self, case, task, public):
        observation = sha256(public["proprio"].tobytes())
        for name, frame in sorted(public["cameras"].items()):
            observation.update(name.encode())
            observation.update(np.asarray(frame["rgb"]).tobytes())
        spec = self._env.action_spec
        return {
            "env_id": self._env_id,
            "task": task,
            "seed": self._info.get("seed", case.get("seed")),
            "split": self._info.get("split"),
            "instance": self._info.get(
                "native_instance",
                self._info.get("instance", self._info.get("instance_id", self._info.get("replica_index"))),
            ),
            **{key: self._info[key] for key in ("protocol_id", "manifest_sha256") if key in self._info},
            "action_contract": spec.contract,
            "action_shape": spec.shape,
            "action_dtype": getattr(spec, "dtype", None),
            "action_frame": getattr(spec, "frame", None),
            "action_components": getattr(spec, "components", ()),
            "action_units": getattr(spec, "units", ()),
            "observed_reset_sha256": observation.hexdigest(),
            **{key: self._info[key] for key in ("reset_sha256", "identity", "horizon") if key in self._info},
        }

    def observe(self):
        if self._env is None:
            raise RuntimeError("Reset the AlphaGym environment first")
        proprio = self._raw["proprioception"]
        cameras = self._raw["cameras"]
        if self._autolife is not None:
            # Sensor frames are acquired on demand. The operator camera is recorder-only.
            proprio = {key: proprio[key] for key in ("qpos", "qvel", "base_pose_wxyz")}
            cameras = {}
        elif not cameras and self._env.default_camera is not None:
            cameras = {self._env.default_camera: self._env.render()}
        parts = tuple(_numeric_parts(proprio))
        cameras = {name: _camera(frame) for name, frame in cameras.items()}
        mobile = self._mobile_observation(cameras) if self._mobile is not None else {}
        return {
            "instruction": self._instruction or self._raw.get("instruction") or "",
            "proprio": np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32),
            "cameras": cameras,
            "robot": self._robot(),
            **mobile,
        }

    def _mobile_observation(self, cameras):
        base, yaw = self._mobile.base()
        transform = self._mobile.base_to_world()
        for camera in cameras.values():
            if camera.get("frame") == "base" and "camera_to_world" in camera:
                camera["camera_to_world"] = transform @ camera["camera_to_world"]
                camera["frame"] = "world"
        return {
            "base_pose": {"position": base.tolist(), "yaw_rad": yaw, "frame": "world"},
            "objects": self._mobile.household.relations,
        }

    def _observe_navigation(self):
        observation = self.observe()
        measure = getattr(self._env, "navigation_frames", None)
        if measure is not None:
            ranging = {f"range:{name}": _camera(frame) for name, frame in measure().items()}
            self._mobile_observation(ranging)
            observation["cameras"].update(ranging)
        return observation

    def _robot(self):
        if self._mobile is not None:
            return self._mobile.measurements()
        return {arm: self._env.robot_state(arm) for arm in _ARMS} if self._franka else {}

    def score(self):
        success = self._info.get("success")
        terminated, truncated = self._finished
        score = {
            "success": success is True,
            "scored": success is not None,
            "terminated": terminated,
            "truncated": truncated,
            "control_steps": self._controls,
        }
        if self._mobile is not None and isinstance(metrics := self._info.get("native_metrics"), Mapping):
            score["native_metrics"] = dict(metrics)
        if self._autolife is not None:
            score.update(self._autolife.score())
        return score

    def evaluate_terminal(self):
        if self._autolife is None:
            raise RuntimeError("The current task has no deferred terminal evaluator")
        self._autolife.evaluate_terminal()
        return self.score()

    def set_tick_guard(self, guard):
        self._guard = guard

    @property
    def backend_features(self):
        return BackendFeatures(
            bounded=True,
            stop=True,
            planner=True,
            faults=bool(self._mobile_arms),
            truth=False,
            oracle=False,
            recording=True,
            stop_requests=False,
        )

    def inject_grasp_miss(self):
        return self._mobile is not None and self._mobile.household.inject_grasp_miss()

    def set_recorder(self, recorder):
        self._recorder = recorder

    def stop(self, mode):
        if mode != "hold":
            raise ValueError(f"Unsupported AlphaGym stop mode {mode!r}")
        self._stopped = True

    def close(self):
        self._mobile = self._autolife = None
        if self._env is not None:
            self._env.close()
            self._env = None

    def _step(self, action, expires):
        if self._stopped:
            raise ControlAbort("operator_stop")
        if self._guard is not None:
            self._guard()
        if monotonic() >= expires:
            raise ControlAbort("motion_lease_expired")
        self._raw, _, terminated, truncated, self._info = self._env.step(action)
        self._controls += 1
        self._finished = (terminated, truncated)
        if self._autolife is not None:
            self._autolife.record()
        elif self._recorder is not None:
            sim_time = self._info.get("sim_time")
            if sim_time is not None:
                physics_step = self._info.get("physics_step")
                self._recorder(
                    self._controls if physics_step is None else physics_step - self._physics_origin,
                    sim_time,
                    self._robot(),
                    None,
                    lambda: self.observe()["cameras"],
                )

    def _native_step(self, args, expires, *, remember_grippers=False):
        spec = self._env.action_spec
        try:
            action = spec.prepare(args["action"])
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidCall("invalid_native_action") from error
        if (spec.low is not None and np.any(action < spec.low)) or (
            spec.high is not None and np.any(action > spec.high)
        ):
            raise InvalidCall("native_action_outside_bounds")
        self._step(action, expires)
        supervisor = self._info.get("supervisor")
        if not isinstance(supervisor, Mapping):
            supervisor = {}
        interventions = [
            {"code": event["code"], "executed_scale": supervisor["executed_scale"]}
            for event in supervisor.get("safety_events", ())
            if event.get("code") in {"ACTION_SCALED", "SAFETY_REJECT"}
        ]
        evidence = {"supervisor_interventions": interventions} if interventions else {}
        if self._info.get("safety_violation"):
            return "safety_violation", evidence
        if supervisor.get("accepted") is False:
            return "motion_blocked", evidence
        if remember_grippers and self._franka:
            self._gripper_targets.update(zip(_ARMS, np.clip(action[6::7], 0.0, 0.08), strict=True))
        return None, evidence

    def _franka_goal(self, name, args, state):
        if name == "gripper_set":
            width = float(args["width_m"])
            if not 0 <= width <= 0.08:
                raise ValueError("Franka gripper width is outside [0, 0.08] m")
            return width, None
        mode = args.get("mode", "absolute")
        if args.get("frame", "world") != "world" or mode not in {"absolute", "delta"}:
            raise ValueError("Franka Cartesian tools need world-frame absolute or delta commands")
        pose = finite_vector(state["ee_pose_wxyz"], 7)
        target = finite_vector(args["position"], 3) + (pose[:3] if mode == "delta" else 0)
        rotation = args.get("rotation")
        orientation = (
            pose[3:] if rotation is None else _rotation_goal(finite_vector(rotation, 3), pose[3:], mode == "delta")
        )
        return target, orientation

    def _franka_step(self, name, args, budget, expires, workspace):
        arm = args.get("arm", "left")
        if arm not in _ARMS:
            raise InvalidCall("unsupported_arm")
        measured = self._robot()
        try:
            target, orientation = self._franka_goal(name, args, measured[arm])
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidCall("invalid_franka_target") from error
        offset = 7 * _ARMS.index(arm)
        for tick in range(budget + 1):
            state = measured[arm]
            action = np.zeros(14)
            # A contacted object's measured aperture can exceed the accepted closing target.
            action[6], action[13] = (self._gripper_targets[side] for side in _ARMS)
            if name == "gripper_set":
                evidence = {"gripper_width_m": float(state["gripper_width_m"])}
                reached = abs(state["gripper_width_m"] - target) <= 0.007
                done = reached and (tick > 0 or target == self._gripper_targets[arm])
                action[offset + 6] = target
            else:
                pose = finite_vector(state["ee_pose_wxyz"], 7)
                if not all(
                    np.all(point >= workspace[0]) and np.all(point <= workspace[1]) for point in (pose[:3], target)
                ):
                    return "outside_workspace", {}
                translation, rotation = target - pose[:3], _rotation_error(pose[3:], orientation)
                evidence = {"ee_pose_wxyz": pose.tolist()}
                distance = np.linalg.norm(translation)
                done = distance <= 0.012 and np.linalg.norm(rotation) <= 0.10
                if self._cartesian_step_m is not None and distance > self._cartesian_step_m:
                    translation *= self._cartesian_step_m / distance
                action[offset : offset + 3] = np.clip(translation, -0.015, 0.015)
                action[offset + 3 : offset + 6] = rotation / max(1.0, np.linalg.norm(rotation) / 0.12)
            if done:
                if name == "gripper_set":
                    self._gripper_targets[arm] = target
                return None, evidence
            if tick == budget or any(self._finished):
                return "control_budget" if tick == budget else "native_boundary", evidence
            reason, interventions = self._native_step({"action": action}, expires)
            if reason:
                return reason, interventions
            measured = self._robot()

    def execute(self, name, args, *, max_controls):
        return self.execute_bounded(
            name, args, max_controls=max_controls, envelope={}, lease={"expires_monotonic": float("inf")}
        )

    def plan_motion(self, name, args):
        if name != "ee_move" or not self._franka or self._env is None:
            return None
        arm = args.get("arm", "left")
        if arm not in _ARMS:
            return {"feasible": False, "reason": "unsupported_arm"}
        target, orientation = self._franka_goal(name, args, self._env.robot_state(arm))
        if np.any(target < _WORKSPACE[0]) or np.any(target > _WORKSPACE[1]):
            return {"feasible": False, "reason": "outside_workspace"}
        return self._env.check_pose_path(arm, target, orientation)

    def _plan(self, name, args, expires):
        remaining = expires - monotonic()
        if remaining <= 0:
            return format_result("failed", 0, "motion_lease_expired")
        if name == "plan_task":
            if self._controls:
                return format_result("failed", 0, "planner_requires_fresh_reset")
            evidence = self._task_planner(self._env, timeout=min(remaining, 60.0))
        else:
            evidence = self.plan_motion("ee_move", args)
        return format_result(
            "ok" if evidence["feasible"] else "failed",
            0,
            evidence.get("reason"),
            **{key: value for key, value in evidence.items() if key != "reason"},
        )

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if name not in self.capabilities or self._env is None:
            return format_result("failed", 0, "unsupported_tool")
        if self._mobile is not None:
            return self._mobile_ticks.bounded(
                self._mobile.execute, name, args, max_controls=max_controls, envelope=envelope, lease=lease
            )
        if self._autolife is not None:
            return self._autolife.execute(name, args, max_controls, envelope, lease)
        if name in {"plan_motion", "plan_task"}:
            return self._plan(name, args, lease["expires_monotonic"])
        budget = min(max_controls, envelope.get("max_controls", max_controls))
        if budget <= 0 or any(self._finished):
            return format_result("failed", 0, "control_budget" if budget <= 0 else "native_boundary")
        if {"max_speed_mps", "max_force_n"} & envelope.keys() or envelope.get("abort_conditions"):
            return format_result("failed", 0, "unsupported_envelope")
        bounds = lease.get("workspace")
        if bounds and (name != "ee_move" or bounds.get("frame") != "world"):
            return format_result("failed", 0, "unsupported_envelope")
        workspace = (
            _WORKSPACE
            if not bounds
            else (
                np.maximum(_WORKSPACE[0], finite_vector(bounds["lower_m"], 3)),
                np.minimum(_WORKSPACE[1], finite_vector(bounds["upper_m"], 3)),
            )
        )
        start = self._controls
        expires = lease["expires_monotonic"]
        try:
            reason, evidence = (
                self._native_step(args, expires, remember_grippers=True)
                if name == "native_step"
                else self._franka_step(name, args, budget, expires, workspace)
            )
        except ControlAbort as error:
            reason, evidence = str(error), {}
        except InvalidCall as error:
            reason, evidence = str(error), {}
        return format_result("failed" if reason else "ok", self._controls - start, reason, **evidence)


def _checkout_identity(config, alpha_gym):
    source = Path(alpha_gym.__file__).resolve().parents[1]
    if config.get("source_root") and source != Path(config["source_root"]).expanduser().resolve():
        raise ValueError("AlphaGym was imported from outside the configured checkout")
    revision = config.get("source_commit")
    if not isinstance(revision, str) or len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("The AlphaGym environment worker needs a full source_commit")
    if config.get("allow_dirty"):
        state = git_state(source)
        if state["commit"] != revision:
            raise ValueError("AlphaGym source_commit does not match the installed checkout")
        identity = {"source_root": str(source), "commit": revision, "dirty_diff_sha256": state["dirty_diff_sha256"]}
    else:
        identity = source_identity(source, revision, ("alpha_gym", "pyproject.toml"), "AlphaGym")
    return identity


def _preflight(gym, backend, env_id, task, cases):
    """Validate the selected resets inside the real interpreter without opening a world."""
    if not cases or not hasattr(gym, "resolve_case"):  # Legacy deployments have no portable Case v2.
        return
    if env_id in {"dual_franka", "dual_flexiv"} and find_spec("pybullet") is None:
        raise ValueError("Install pybullet in the configured AlphaGym worker")
    if env_id in {"autolife", "behavior_1k"}:
        if find_spec("grpc") is None:
            raise ValueError("Configure a worker endpoint and install AlphaGym remote dependencies")
    for case in cases:
        if env_id == "dual_franka" and (
            task in ("composition", COMPOSE_PROTOCOL) or str(task).startswith("composition/")
        ):
            backend._composition(case)
            continue
        options = _options(env_id, task, backend._options, case)
        if env_id in {"autolife", "behavior_1k"}:
            endpoint = options.get("endpoint")
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError("Configure a worker endpoint and install AlphaGym remote dependencies")
        if case.get("seed") is not None and options.setdefault("seed", case["seed"]) != case["seed"]:
            raise ValueError("Configured seed differs from the selected case")
        checked = gym.preflight(env_id, task=task, **options)
        if case.get("schema") == "alpha_gym_case/v2":
            actual = checked["case"]
            for field in ("env_id", "task_id", "instance", "split", "seed", "manifest_sha256"):
                if actual.get(field) != case.get(field):
                    raise ValueError(f"Worker preflight disagrees with the planned case field {field}")


def build(config):
    try:
        import alpha_gym
    except ImportError as error:
        raise RuntimeError("The AlphaGym environment worker needs the pinned AlphaGym checkout") from error
    if not hasattr(alpha_gym, "make_env"):
        raise ValueError("This AlphaGym revision does not provide make_env")
    if "source_distribution" in config:
        identity = {"source_distribution": verify_installed_alphagym(config)}
    else:
        identity = _checkout_identity(config, alpha_gym)
    env_id, task = canonical_env(config["env_id"]), config.get("env_task")
    names = {canonical_env(key): key for key in alpha_gym.list_envs()}
    if env_id not in names:
        raise ValueError(f"Unknown AlphaGym environment {env_id!r}")
    factory = alpha_gym.make_env
    if names[env_id] != env_id:
        # The pinned 0.6.0 wheel predates canonical IDs and Case v2.
        def factory(name, **settings):
            settings.pop("seed", None)
            return alpha_gym.make_env(names[name], **settings)

    if env_id == "libero_classic":
        from .libero import AlphaGymLibero

        backend = AlphaGymLibero(factory, {**identity, "env_id": env_id}, config)
        _preflight(alpha_gym, backend, env_id, task, config.get("_preflight_cases"))
        return backend
    if config.get("hive_pi") is not None:
        raise ValueError("The normalized LIBERO learned actuator requires libero_classic")
    pddlstream = config.get("pddlstream", False)
    if type(pddlstream) is not bool:
        raise ValueError("AlphaGym pddlstream must be Boolean")
    planner = None
    if pddlstream:
        from .alphagym_block_planner import plan_task, solver_lock

        planner = plan_task
        identity["task_solver_lock"] = solver_lock()
    backend = AlphaGymEnvBackend(
        factory,
        env_id,
        task,
        config.get("env_options", {}),
        {**identity, "env_id": env_id},
        task_planner=planner,
        cartesian_step_m=config.get("franka_cartesian_step_m"),
        mobile_household=config.get("mobile_household", False),
        autolife_tools=config.get("autolife_tools", False),
        control_limit=config.get("_control_limit"),
        resolve_case=getattr(alpha_gym, "resolve_case", None),
    )
    _preflight(alpha_gym, backend, env_id, task, config.get("_preflight_cases"))
    return backend
