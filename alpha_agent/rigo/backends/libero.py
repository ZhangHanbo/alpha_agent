"""Pinned LIBERO episodes with calibrated observations and bounded Panda tools."""

from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

from ..core.errors import ControlAbort


LIBERO_REVISION = "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
CAMERAS = ("agentview", "robot0_eye_in_hand")
HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
_SETTLE_STEPS = 10
_OPEN_WIDTH_M = 0.08
_POSITION_TOLERANCE_M = 0.007
_ROTATION_TOLERANCE_RAD = 0.10
_HIVE_ACTION_CONTRACT = "libero.normalized_delta7/v1"
_HIVE_IMAGE_SIZES = {"hive": 256, "openpi": 224}
_HIVE_TRANSLATION_SCALE = 0.05
_HIVE_ROTATION_SCALE = 0.5


def _integer(value, description, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{description} must be an integer of at least {minimum}")
    return value


def _command_vector(value):
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    return vector if vector.shape == (3,) and np.isfinite(vector).all() else None


def _read_init_states(suite, task_id):
    import torch

    # The pinned benchmark serializes NumPy arrays inside its PyTorch files.
    with torch.serialization.safe_globals(
        [
            np.ndarray,
            np.dtype,
            np.core.multiarray._reconstruct,
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
        ]
    ):
        return suite.get_task_init_states(task_id)


def _hive_settings(value):
    if value is None:
        return None
    required = {"endpoint", "expected_metadata", "max_speed_mps"}
    optional = {"protocol", "max_chunk_controls"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError("LIBERO hive_pi requires endpoint, expected_metadata, and max_speed_mps")
    metadata = value["expected_metadata"]
    checkpoint = metadata.get("checkpoint_sha256") if isinstance(metadata, dict) else None
    if (
        not isinstance(checkpoint, str)
        or re.fullmatch(r"[0-9a-f]{64}", checkpoint) is None
        or metadata.get("action_contract") != _HIVE_ACTION_CONTRACT
    ):
        raise ValueError("HIVE requires the expected checkpoint SHA-256 and LIBERO normalized delta-7 metadata")
    protocol = value.get("protocol", "hive")
    if not isinstance(protocol, str) or protocol not in _HIVE_IMAGE_SIZES:
        raise ValueError("Unsupported LIBERO learned policy protocol")
    chunk = _integer(value.get("max_chunk_controls", 5), "HIVE chunk controls", minimum=1)
    speed = value["max_speed_mps"]
    if type(speed) not in {int, float} or not 0 < speed <= 1.0 or chunk > 5:
        raise ValueError("HIVE learned motion requires a valid speed and chunk bound")
    return {
        "endpoint": value["endpoint"],
        "expected_metadata": dict(metadata),
        "max_speed_mps": float(speed),
        "protocol": protocol,
        "max_chunk_controls": chunk,
    }


def build(config):
    hive = _hive_settings(config.get("hive_pi"))
    source = Path(config["source_root"]).expanduser().resolve()
    git = ["git", "-C", str(source)]
    try:
        root = Path(subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip())
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output([*git, "status", "--porcelain", "--", "libero"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("LIBERO requires an official pinned source checkout") from error
    if root.resolve() != source or revision != LIBERO_REVISION or dirty:
        raise ValueError(f"LIBERO requires clean source at {LIBERO_REVISION}")

    config_root = Path(config.get("config_root", source.parent / "rigo-libero-config")).expanduser().resolve()
    if not (config_root / "config.yaml").is_file():
        raise ValueError(f"Missing LIBERO config under {config_root}. Run deploy/envs/provision_libero.sh first.")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_root)

    if sys.platform == "darwin":
        # MuJoCo 2.3.7 eagerly loads CGL from an incorrect framework path.
        # RoboSuite uses its own explicit GLFW context, so skip that import.
        requested_gl = os.environ.get("MUJOCO_GL")
        os.environ["MUJOCO_GL"] = "disable"
        try:
            import_module("mujoco")
        finally:
            if requested_gl is None:
                os.environ.pop("MUJOCO_GL")
            else:
                os.environ["MUJOCO_GL"] = requested_gl

    from libero import libero
    from robosuite import macros

    package = source / "libero" / "libero"
    if Path(libero.__file__).resolve() != package / "__init__.py":
        raise ValueError(f"LIBERO was imported from {libero.__file__}, not the configured source root")
    for key, folder in (("assets", "assets"), ("bddl_files", "bddl_files"), ("init_states", "init_files")):
        if Path(libero.get_libero_path(key)).resolve() != package / folder:
            raise ValueError(f"LIBERO {key} must come from the pinned checkout")
    macros.IMAGE_CONVENTION = "opencv"
    expected_size = _HIVE_IMAGE_SIZES[hive["protocol"]] if hive else None
    size = _integer(config.get("image_size", expected_size or 128), "LIBERO image size", minimum=64)
    if size > 512:
        raise ValueError("LIBERO image size cannot exceed 512")
    identity = {
        "commit": revision,
        "mujoco": version("mujoco"),
        "robosuite": version("robosuite"),
        "torch": version("torch"),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "image_size": size,
        "camera_convention": "opencv",
    }
    if hive is not None:
        if size != expected_size:
            raise ValueError(f"The {hive['protocol']} LIBERO policy requires {expected_size}px square RGB")
        if identity["robosuite"] != "1.4.1" or identity["mujoco"] != "2.3.7":
            raise ValueError("The LIBERO learned actuator requires pinned RoboSuite 1.4.1 and MuJoCo 2.3.7")
    return LiberoBackend(identity, image_size=size, hive_pi=hive)


class LiberoBackend:
    capabilities = frozenset({"ee_move", "gripper_set"})
    embodiment = {
        "name": "libero-panda",
        "arms": ["arm"],
        "frames": ["world"],
        "control_hz": 20,
        "gripper_width_m": [0.0, _OPEN_WIDTH_M],
        "cameras": list(CAMERAS),
    }

    def __init__(self, identity, *, image_size, hive_pi=None):
        self.identity = identity
        self.image_size = image_size
        self.env = None
        self._raw = None
        self._recorder = None
        self._tick_guard = None
        self._episode_id = uuid4().hex
        self._vla_requests = set()
        self._hive = hive_pi
        if hive_pi is not None:
            from ..runtime.tools.providers.hive_pi import LocalWebsocketPolicy

            self._hive_policy = LocalWebsocketPolicy(
                hive_pi["endpoint"], expected_metadata=hive_pi["expected_metadata"]
            )
            self.capabilities = self.capabilities | {"vla_act"}
            self.identity = {
                **identity,
                "hive_pi": {key: value for key, value in hive_pi.items() if key != "endpoint"},
            }

    def reset(self, case):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite_name = case.get("suite", "libero_spatial")
        if suite_name not in HORIZONS:
            raise ValueError(f"Unknown LIBERO suite {suite_name!r}")
        task_id = _integer(case["task_id"], "LIBERO task ID")
        index = _integer(case["initial_state_index"], "LIBERO initial-state index")
        seed = _integer(case["seed"], "LIBERO seed")
        suite = benchmark.get_benchmark_dict()[suite_name]()
        if task_id >= suite.n_tasks:
            raise ValueError(f"LIBERO suite {suite_name!r} has no task {task_id}")
        task = suite.get_task(task_id)
        states = _read_init_states(suite, task_id)
        if index >= len(states):
            raise ValueError(f"LIBERO task {task_id} has no initial state {index}")
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.close()
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_names=list(CAMERAS),
            camera_depths=True,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
            hard_reset=False,
            horizon=HORIZONS[suite_name] + _SETTLE_STEPS,
        )
        try:
            self._workspace_origin = np.asarray(self.env.env.workspace_offset, dtype=float)
            self.env.seed(seed)
            self.env.reset()
            initial_state = np.asarray(states[index], dtype=float)
            self.env.set_init_state(initial_state)
            self._episode_id = uuid4().hex
            self._vla_requests.clear()
            self._controls = 0
            self._horizon = HORIZONS[suite_name]
            self._native_done = False
            self._instruction = str(task.language)
            self._grip = -1.0
            settle = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._grip])
            for _ in range(_SETTLE_STEPS):
                self._raw, _, done, _ = self.env.step(settle)
                if done or self.env.check_success():
                    raise RuntimeError("LIBERO terminated during initial settling")
            self.case_identity = {
                "suite": suite_name,
                "task_id": task_id,
                "initial_state_index": index,
                "seed": seed,
                "bddl_sha256": sha256(bddl.read_bytes()).hexdigest(),
                "initial_state_sha256": sha256(initial_state.astype("<f8", copy=False).tobytes()).hexdigest(),
            }
            if self._hive is not None:
                self._check_hive_controller()
            self._record_tick()
            return self.observe()
        except BaseException:
            self.close()
            raise

    def _pose(self):
        return self._raw["robot0_eef_pos"], self._raw["robot0_eef_quat"]

    def _gripper_width(self):
        left, right = self._raw["robot0_gripper_qpos"]
        return float(np.clip(left - right, 0.0, _OPEN_WIDTH_M))

    def _pose_evidence(self):
        position, xyzw = self._pose()
        return {
            "ee_pose_wxyz": np.r_[position, xyzw[3], xyzw[:3]].tolist(),
            "gripper_width_m": self._gripper_width(),
            "frame": "world",
        }

    def set_recorder(self, recorder):
        self._recorder = recorder

    def set_tick_guard(self, guard):
        self._tick_guard = guard

    def _record_tick(self, action=None):
        if self._recorder is None:
            return
        robot = {
            **self._pose_evidence(),
            "qpos": self.env.robots[0]._joint_positions,
            "bilateral_contact": self._bilateral_contact(),
        }
        if action is not None:
            robot["controller_action"] = action
        sim = self.env.sim.data
        objects = {
            name: {"pose_wxyz": np.r_[sim.body_xpos[index], sim.body_xquat[index]]}
            for name, index in self.env.env.obj_body_id.items()
        }
        self._recorder(
            self._controls,
            self._controls / self.embodiment["control_hz"],
            {"arm": robot},
            objects,
            lambda: {camera: self._raw[f"{camera}_image"] for camera in CAMERAS},
        )

    def _bilateral_contact(self):
        sim = self.env.sim
        gripper = self.env.robots[0].gripper
        pads = [
            set(map(sim.model.geom_name2id, gripper.important_geoms[f"{side}_fingerpad"])) for side in ("left", "right")
        ]
        touched = [set(), set()]
        gripper_geoms = set(map(sim.model.geom_name2id, gripper.contact_geoms))
        for contact in sim.data.contact[: sim.data.ncon]:
            for pad_ids, other_bodies in zip(pads, touched, strict=True):
                if contact.geom1 in pad_ids and contact.geom2 not in gripper_geoms:
                    other_bodies.add(sim.model.geom_bodyid[contact.geom2])
                if contact.geom2 in pad_ids and contact.geom1 not in gripper_geoms:
                    other_bodies.add(sim.model.geom_bodyid[contact.geom1])
        return bool(touched[0] & touched[1])

    def observe(self):
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
            get_real_depth_map,
        )

        if self._raw is None:
            raise RuntimeError("Reset LIBERO before observing")
        cameras = {}
        sim = self.env.sim
        for camera in CAMERAS:
            rgb = np.ascontiguousarray(self._raw[f"{camera}_image"])
            height, width = rgb.shape[:2]
            depth = np.asarray(self._raw[f"{camera}_depth"])[..., 0]
            cameras[camera] = {
                "rgb": rgb,
                "depth": get_real_depth_map(sim, depth),
                "intrinsics": get_camera_intrinsic_matrix(sim, camera, height, width),
                "camera_to_world": get_camera_extrinsic_matrix(sim, camera),
                "frame": "world",
            }
        position, xyzw = self._pose()
        proprio = np.r_[position, xyzw, self._raw["robot0_gripper_qpos"]]
        robot = {
            **self._pose_evidence(),
            "gripper_open": self._gripper_width() >= 0.07,
            "bilateral_contact": self._bilateral_contact(),
        }
        return {"instruction": self._instruction, "proprio": proprio, "cameras": cameras, "robot": {"arm": robot}}

    def score(self):
        if self.env is None:
            raise RuntimeError("Reset LIBERO before scoring")
        success = bool(self.env.check_success())
        truncated = self._controls >= self._horizon and not success
        return {
            "success": success,
            "terminated": success or (self._native_done and not truncated),
            "truncated": truncated,
            "control_steps": self._controls,
        }

    def _step(self, action):
        if self._tick_guard is not None:
            self._tick_guard()
        self._raw, _, done, _ = self.env.step(action)
        self._native_done = bool(done)
        self._grip = float(action[6])
        self._controls += 1
        self._record_tick(action)

    def _goal(self, args):
        from scipy.spatial.transform import Rotation

        if args.get("arm") != "arm":
            return "unknown_arm", None, None
        position = _command_vector(args.get("position"))
        rotation = _command_vector(args.get("rotation")) if "rotation" in args else None
        mode = args.get("mode", "absolute")
        if args.get("frame", "world") != "world" or mode not in {"absolute", "delta"}:
            return "unsupported_motion_frame_or_mode", None, None
        if position is None or ("rotation" in args and rotation is None):
            return "invalid_motion_target", None, None
        if rotation is not None and np.linalg.norm(rotation) > 2 * np.pi:
            return "invalid_motion_target", None, None
        current_position, current_quaternion = self._pose()
        current_orientation = Rotation.from_quat(current_quaternion)
        goal = current_position + position if mode == "delta" else position
        orientation = Rotation.from_rotvec(rotation) if rotation is not None else current_orientation
        if mode == "delta" and rotation is not None:
            orientation = orientation * current_orientation
        workspace_goal = goal - self._workspace_origin
        if not (np.abs(workspace_goal[:2]) <= (0.75, 0.75)).all() or not -0.12 <= workspace_goal[2] <= 0.75:
            return "outside_workspace", goal, orientation
        return None, goal, orientation

    def plan_motion(self, name, args):
        if name != "ee_move":
            return None
        reason, goal, _ = self._goal(args)
        return {
            "assessment": "workspace_only",
            "native_collision_guard": False,
            "frame": "world",
            "goal": None if goal is None else goal.tolist(),
            "feasible": reason is None,
            "reason": reason,
        }

    def _motion_limits(self):
        return np.asarray(self.env.robots[0].controller.output_max, dtype=float)

    def _succeeded(self):
        return self.env.check_success()

    def _move(self, args, budget, deadline):
        from scipy.spatial.transform import Rotation

        reason, goal, orientation = self._goal(args)
        if reason:
            return reason, {}

        limits = self._motion_limits()
        for step in range(budget + 1):
            point, quaternion = self._pose()
            translation_error = goal - point
            rotation_error = (orientation * Rotation.from_quat(quaternion).inv()).as_rotvec()
            if (
                np.linalg.norm(translation_error) <= _POSITION_TOLERANCE_M
                and np.linalg.norm(rotation_error) <= _ROTATION_TOLERANCE_RAD
            ):
                return None, self._pose_evidence()
            if self._native_done or self._succeeded():
                return "episode_finished", self._pose_evidence()
            if step < budget:
                if monotonic() >= deadline:
                    return "motion_lease_expired", self._pose_evidence()
                delta = np.clip(np.r_[translation_error, rotation_error] / limits, -1.0, 1.0)
                self._step(np.r_[delta, self._grip])
        return "control_budget", self._pose_evidence()

    def _gripper(self, args, budget, deadline):
        width = args.get("width_m")
        if type(width) not in (int, float) or width not in (0.0, _OPEN_WIDTH_M):
            return "unsupported_gripper_width", {}
        target_grip = -1.0 if width == _OPEN_WIDTH_M else 1.0
        command = np.r_[np.zeros(6), target_grip]
        settle = 15
        start = self._controls
        for _ in range(min(settle, budget)):
            if monotonic() >= deadline:
                return "motion_lease_expired", {"gripper_width_m": self._gripper_width()}
            self._step(command)
            if self._native_done or self._succeeded():
                break
        evidence = {"gripper_width_m": self._gripper_width(), "requested_width_m": width}
        if self._succeeded() or self._controls - start == settle:
            return None, evidence
        return "control_budget", evidence

    def execute(self, name, args, *, max_controls):
        return self._execute(name, args, max_controls, float("inf"))

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if name == "vla_act":
            return self._vla_act(args, max_controls, envelope, lease)
        if (
            {"max_speed_mps", "max_force_n"} & envelope.keys()
            or envelope.get("abort_conditions")
            or lease.get("stop_mode", "hold") != "hold"
        ):
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        deadline = lease["expires_monotonic"]
        if monotonic() >= deadline:
            return {"status": "failed", "controls": 0, "reason": "motion_lease_expired"}
        budget = min(max_controls, envelope.get("max_controls", max_controls))
        return self._execute(name, args, budget, deadline)

    def _execute(self, name, args, max_controls, deadline):
        if name not in self.capabilities:
            return {"status": "failed", "controls": 0, "reason": "unsupported_tool"}
        if name == "vla_act":
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        if args.get("arm") != "arm":
            return {"status": "failed", "controls": 0, "reason": "unknown_arm"}
        if type(max_controls) is not int or max_controls < 1:
            return {"status": "failed", "controls": 0, "reason": "control_budget"}
        score = self.score()
        if score["terminated"] or score["truncated"]:
            return {"status": "failed", "controls": 0, "reason": "episode_finished"}
        start = self._controls
        budget = min(max_controls, self._horizon - start)
        operation = self._move if name == "ee_move" else self._gripper
        try:
            reason, evidence = operation(args, budget, deadline)
        except ControlAbort as error:
            reason, evidence = str(error), self._pose_evidence()
        result = {"status": "failed" if reason else "ok", "controls": self._controls - start}
        if reason:
            result["reason"] = reason
        if evidence:
            result["evidence"] = evidence
        return result

    def _check_hive_controller(self):
        (robot,) = self.env.robots
        controller = robot.controller
        scale = np.r_[np.full(3, _HIVE_TRANSLATION_SCALE), np.full(3, _HIVE_ROTATION_SCALE)]
        if (
            controller.name != "OSC_POSE"
            or controller.use_delta is not True
            or controller.impedance_mode != "fixed"
            or controller.control_dim != 6
            or robot.action_dim != 7
            or robot.control_freq != 20
            or not np.array_equal(controller.input_max, np.ones(6))
            or not np.array_equal(controller.input_min, -np.ones(6))
            or not np.array_equal(controller.output_max, scale)
            or not np.array_equal(controller.output_min, -scale)
        ):
            raise ValueError("LIBERO learned policy requires the calibrated Panda delta controller")

    def _vla_act(self, args, max_controls, envelope, lease):
        from ..runtime.tools.providers.hive_pi import HivePiActuator, LiberoActionLimits

        if self._hive is None:
            return {"status": "failed", "controls": 0, "reason": "unsupported_tool"}
        if lease.get("require_control_rate"):
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        if self.env is None:
            return {"status": "failed", "controls": 0, "reason": "episode_unavailable"}
        score = self.score()
        if score["terminated"] or score["truncated"]:
            return {"status": "failed", "controls": 0, "reason": "episode_finished"}
        try:
            self._check_hive_controller()
        except (AttributeError, TypeError, ValueError):
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        if type(max_controls) is not int or type(args.get("max_controls")) is not int:
            return {"status": "failed", "controls": 0, "reason": "control_budget"}
        budget = min(max_controls, args["max_controls"], self._horizon - self._controls)
        origin = _command_vector(self._workspace_origin)
        if origin is None:
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        lower = origin + np.array([-0.75, -0.75, -0.12])
        upper = origin + np.array([0.75, 0.75, 0.75])
        workspace = lease.get("workspace")
        if workspace is not None:
            if not isinstance(workspace, dict) or workspace.get("frame") != "world":
                return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
            requested_lower = _command_vector(workspace.get("lower_m"))
            requested_upper = _command_vector(workspace.get("upper_m"))
            if requested_lower is None or requested_upper is None:
                return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
            lower = np.maximum(lower, requested_lower)
            upper = np.minimum(upper, requested_upper)
            if not (lower < upper).all():
                return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        limits = LiberoActionLimits(
            lower_m=lower,
            upper_m=upper,
            translation_scale_m=(_HIVE_TRANSLATION_SCALE,) * 3,
            control_hz=20,
            max_speed_mps=self._hive["max_speed_mps"],
        )
        actuator = HivePiActuator(
            self._hive_policy,
            limits,
            protocol=self._hive["protocol"],
            max_chunk_controls=self._hive["max_chunk_controls"],
        )
        return self._execute_chunk(actuator, args, budget, envelope, lease)

    def _execute_chunk(self, actuator, args, budget, envelope, lease):
        start = self._controls
        try:
            inputs = self._hive_observation()
            inputs.update(
                episode_id=lease.get("episode_id") or self._episode_id,
                request_id=lease.get("request_id") or uuid4().hex,
                skill_call_id=lease.get("skill_call_id") or uuid4().hex,
                observation_id=lease.get("observation_id") or f"{self._episode_id}/{start}",
            )
            if "trial_id" in lease:
                inputs["trial_id"] = lease["trial_id"]
            if inputs["request_id"] in self._vla_requests:
                return {"status": "failed", "controls": 0, "reason": "duplicate_request"}
            self._vla_requests.add(inputs["request_id"])
            result = actuator.execute(
                inputs,
                args.get("subgoal"),
                max_controls=budget,
                envelope=envelope,
                lease=lease,
                step=self._hive_step,
                current_position=lambda: self._pose()[0],
            )
            if "request_id" in lease:
                evidence = result.setdefault("evidence", {})
                for key in ("episode_id", "request_id", "skill_call_id", "observation_id"):
                    evidence[key] = inputs[key]
                if "trial_id" in inputs:
                    evidence["trial_id"] = inputs["trial_id"]
                evidence.update(
                    control_step=start, control_step_after=self._controls, executed_controls=self._controls - start
                )
            return result
        except ControlAbort as error:
            return {
                "status": "failed",
                "controls": self._controls - start,
                "reason": str(error),
                "evidence": self._pose_evidence(),
            }

    def _hive_observation(self):
        from robosuite.utils.transform_utils import quat2axisangle

        position, orientation = self._pose()
        # OpenCV observations already reverse the native OpenGL row order.
        # Reversing columns completes the upstream HIVE/OpenPI rotation.
        return {
            "image": np.ascontiguousarray(self._raw[f"{CAMERAS[0]}_image"][:, ::-1]),
            "wrist_image": np.ascontiguousarray(self._raw[f"{CAMERAS[1]}_image"][:, ::-1]),
            "state": np.r_[position, quat2axisangle(orientation.copy()), self._raw["robot0_gripper_qpos"]],
            "episode_id": self._episode_id,
            "control_step": self._controls,
        }

    def _hive_step(self, action, deadline):
        if monotonic() >= deadline:
            raise TimeoutError("Learned actuator lease expired at the native boundary")
        self._step(action)
        return self._native_done or self._controls >= self._horizon or bool(self._succeeded())

    def close(self):
        env, self.env = self.env, None
        self._raw = None
        if env is not None:
            env.close()


class AlphaGymLibero(LiberoBackend):
    """Reuse Panda tools while Alpha Gym owns the only native reset, clock and score."""

    def __init__(self, make_env, identity, config):
        hive = _hive_settings(config.get("hive_pi"))
        if hive is not None:
            if hive["expected_metadata"].get("output_mode") != "raw_chunk":
                raise ValueError("Alpha Gym Classic LIBERO requires a raw learned action chunk")
            self.tool_overrides = {"vla_act": {"postconditions": ("policy_prefix",)}}
        self._factory = make_env
        self._task = config.get("env_task")
        self._options = dict(config.get("env_options", {}))
        expected = _HIVE_IMAGE_SIZES[hive["protocol"]] if hive else None
        size = self._options.setdefault("image_size", config.get("image_size", expected or 128))
        if expected and size != expected:
            raise ValueError(f"The {hive['protocol']} LIBERO policy requires {expected}px square RGB")
        if config.get("mobile_household") or config.get("pddlstream"):
            raise ValueError("Classic LIBERO does not support mobile or PDDLStream controls")
        super().__init__({**identity, "libero_revision": LIBERO_REVISION}, image_size=size, hive_pi=hive)

    def reset(self, case):
        self.close()
        suite = case.get("suite")
        task_id = case.get("task_id")
        if type(task_id) is int:
            native_suite = (self._task or "").partition("/")[0] or suite
            task = f"{native_suite}/{task_id}"
        else:
            task = task_id or self._task
        if not isinstance(task, str) or (self._task and task != self._task):
            raise ValueError("Classic LIBERO task differs from the selected case")
        if suite not in (None, "alphagym", task.partition("/")[0]) or case.get("condition", "nominal") != "nominal":
            raise ValueError("Classic LIBERO requires the same native suite and an unfaulted case")
        instances = [
            obj[key]
            for obj, key in (
                (case, "initial_state_index"),
                (case, "instance"),
                (self._options, "instance"),
            )
            if key in obj
        ]
        if not instances or any(type(i) is not int or i != instances[0] or i < 0 for i in instances):
            raise ValueError("Classic LIBERO requires one consistent saved instance")
        seed = _integer(case.get("seed"), "LIBERO seed")
        self.env = self._factory(
            "libero_classic", task=task, **{**self._options, "instance": instances[0], "seed": seed}
        )
        try:
            spec = self.env.action_spec
            if (spec.contract, spec.shape, spec.frame) != (_HIVE_ACTION_CONTRACT, (7,), "world"):
                raise ValueError("Classic LIBERO requires native normalized world-frame delta-7 actions")
            obs, info = self.env.reset(seed=seed)
            native = info["identity"]["libero"]
            if native["commit"] != LIBERO_REVISION or native["settle_steps"] != _SETTLE_STEPS:
                raise ValueError("Classic LIBERO reset protocol changed")
            self.case_identity = {
                **native,
                "seed": seed,
                "env_id": self.identity["env_id"],
                "task": task,
                "instance": info["instance"],
                "horizon": info["horizon"],
                "control_dt": info["control_dt"],
                "action_shape": spec.shape,
                "action_frame": spec.frame,
                "action_dtype": spec.dtype,
                "action_components": spec.components,
                "action_units": spec.units,
            }
            self._episode_id = uuid4().hex
            self._vla_requests.clear()
            self._workspace_origin = np.asarray(info["workspace_origin"])
            self._scale = np.asarray(info["controller_scale"])
            self._horizon, self._grip = info["horizon"], -1.0
            self._check_hive_controller()
            self._capture(obs, info, False, False)
            self._record_tick()
            return self.observe()
        except BaseException:
            self.close()
            raise

    def _check_hive_controller(self):
        scale = np.r_[np.full(3, _HIVE_TRANSLATION_SCALE), np.full(3, _HIVE_ROTATION_SCALE)]
        if self.case_identity["control_dt"] != 0.05 or not np.array_equal(self._scale, scale):
            raise ValueError("Classic LIBERO controller scale or control rate changed")

    def _motion_limits(self):
        return self._scale

    def _capture(self, obs, info, terminated, truncated):
        self._controls = info["control_step"]
        self._native_done = terminated or truncated
        self._score = {
            "success": info["success"],
            "terminated": terminated,
            "truncated": truncated,
            "control_steps": self._controls,
        }
        self._raw = dict(obs["proprioception"])
        self._instruction = obs["instruction"]
        self._cameras = {}
        for name, frame in obs["cameras"].items():
            self._raw[f"{name}_image"] = frame["rgb"]
            self._cameras[name] = {
                "rgb": frame["rgb"],
                "depth": frame["depth"],
                "intrinsics": frame["intrinsics"],
                "camera_to_world": frame["extrinsics"],
                "frame": frame["frame"],
            }

    def observe(self):
        if self.env is None:
            raise RuntimeError("Reset LIBERO before observing")
        position, xyzw = self._pose()
        return {
            "instruction": self._instruction,
            "proprio": np.r_[position, xyzw, self._raw["robot0_gripper_qpos"]],
            "cameras": self._cameras,
            "robot": {"arm": self.env.robot_state("arm")},
        }

    def _record_tick(self, action=None):
        if self._recorder is not None:
            robot = {**self.env.robot_state("arm"), "qpos": self._raw["robot0_joint_pos"]}
            if action is not None:
                robot["controller_action"] = action
            self._recorder(self._controls, self._controls / 20, {"arm": robot}, None, lambda: self._cameras)

    def _step(self, action):
        if self._tick_guard is not None:
            self._tick_guard()
        obs, _, terminated, truncated, info = self.env.step(action)
        self._capture(obs, info, terminated, truncated)
        self._grip = float(action[6])
        self._record_tick(action)

    def _succeeded(self):
        return self._score["success"]

    def score(self):
        if self.env is None:
            raise RuntimeError("Reset LIBERO before scoring")
        return dict(self._score)
