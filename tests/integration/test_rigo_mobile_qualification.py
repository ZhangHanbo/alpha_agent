"""Exercise RGB-D mobile skills through AlphaGym's public environment contract."""

from contextlib import contextmanager
from math import cos, sin
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.backends.alphagym_env import AlphaGymEnvBackend
from alpha_agent.rigo.core.jsonio import read_json
from scripts import qualify_mobile_household
from scripts.qualify_mobile_household import BENCHMARKS, qualify


_HANDLE = np.array([0.84, 0.59, 0.60])
_PAYLOAD = np.array([0.84, -0.60, 0.60])
_DESTINATION = np.array([1.28, 0.63, 0.60])
_BLOCK = np.array([0.10, 0.57, 0.24])
_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])
_CAMERA[:3, 3] = [0.5, 0.0, 2.0]
_INTRINSICS = np.array([[150.0, 0, 115], [0, 150.0, 120], [0, 0, 1.0]])
_COMMIT = "1" * 40


def _pixel(point):
    local = _CAMERA[:3, :3] @ (point - _CAMERA[:3, 3])
    return np.rint((_INTRINSICS @ local)[:2] / local[2]).astype(int).tolist()


def _view(point, **options):
    return {"camera": "overhead", "pixel": _pixel(np.array(point)), **options}


class MobileFixtureEnv:
    default_camera = None

    def __init__(self, native_split, instance, arms):
        self.split, self.instance = native_split, instance
        self.mobile_control_spec = {
            "contract": "mobile_cartesian_delta/v1",
            "arms": {arm: {"open_width_m": 0.08} for arm in arms},
            "arm_step_m": 0.028,
            "base_step_m": 0.04,
            "base_yaw_step_rad": 0.08,
        }
        self.action_spec = SimpleNamespace(
            shape=(10,),
            contract="fixture_mobile/v1",
            dtype="float64",
            low=-np.ones(10),
            high=np.ones(10),
            prepare=self.prepare,
        )
        rng = np.random.default_rng(44)
        self.textures = [rng.integers(20, 230, (9, 9, 3), dtype=np.uint8) for _ in range(3)]

    @staticmethod
    def prepare(action):
        return np.asarray(action, dtype=float)

    def reset(self, *, seed):
        self.seed, self.steps = seed, 0
        self.base, self.yaw, self.ee = np.zeros(3), 0.0, np.array([0.45, 0.0, 0.80])
        self.handle, self.payload = _HANDLE.copy(), _PAYLOAD.copy()
        self.width, self.held = 0.08, None
        return self.observation(), self.info()

    def robot_state(self, name):
        if name == "base":
            return {"frame": "world", "position": self.base.copy(), "yaw_rad": self.yaw}
        if name == "left":
            return {
                "frame": "world",
                "ee_pose_wxyz": np.r_[self.base + [0.45, 0.25, 0.8], [1.0, 0.0, 0.0, 0.0]],
                "gripper_width_m": 0.08,
            }
        assert name == "right"
        return {"frame": "world", "ee_pose_wxyz": np.r_[self.ee, [1.0, 0.0, 0.0, 0.0]], "gripper_width_m": self.width}

    def encode_mobile_action(
        self, arm=None, translation_m=None, rotation_rad=None, base_delta=None, gripper_widths=None
    ):
        assert arm in (None, "right")
        rotation = np.zeros(3) if rotation_rad is None else rotation_rad
        delta = np.zeros(3) if translation_m is None else translation_m
        base = np.zeros(3) if base_delta is None else base_delta
        width = (gripper_widths or {}).get("right", self.width)
        return np.r_[delta, rotation, base, width]

    def info(self):
        native_success = self.payload[0] > 1.18 and self.handle[1] < 0.66 and self.held is None
        success = None if self.split == "train" and self.steps == 0 else bool(native_success)
        return {
            "success": success,
            "split": self.split,
            "native_instance": self.instance,
            "reset_sha256": f"{self.seed:064x}",
            "sim_time": self.steps * 0.05,
        }

    def _grip(self, target):
        if target > 0.07:
            if self.held == "payload" and self.payload[0] > 1.1:
                self.payload[2] = _DESTINATION[2]
            self.width, self.held = 0.08, None
            return
        if self.width >= 0.07:
            if np.linalg.norm(self.ee - self.payload) < 0.045:
                self.held = "payload"
            elif np.linalg.norm(self.ee - self.handle) < 0.045:
                self.held = "handle"
        self.width = 0.032 if self.held else float(np.clip(target, 0.0, 0.08))

    def step(self, action):
        delta, rotation, base, target = action[:3], action[3:6], action[6:9], action[9]
        assert not np.any(rotation)
        c, s = cos(self.yaw), sin(self.yaw)
        world = np.array([c * base[0] - s * base[1], s * base[0] + c * base[1], 0.0])
        self.base += world
        self.yaw += base[2]
        self.ee += delta + world
        if self.held == "handle":
            self.handle[1] += delta[1]
        if self.held == "payload":
            self.payload += delta + world
        self._grip(target)
        self.steps += 1
        return self.observation(), 0.0, False, False, self.info()

    def observation(self):
        rgb = np.zeros((240, 240, 3), dtype=np.uint8)
        depth = np.full((240, 240), 2.0, dtype=np.float32)
        x, y = _pixel(_BLOCK)
        depth[y - 8 : y + 9, x - 8 : x + 9] = 2 - _BLOCK[2]
        for point, patch in zip((self.handle, _DESTINATION, self.payload), self.textures, strict=True):
            x, y = _pixel(point)
            rgb[y - 4 : y + 5, x - 4 : x + 5] = patch
            depth[y - 4 : y + 5, x - 4 : x + 5] = 2 - point[2]
        extrinsic, frame = _CAMERA, "world"
        if self.split == "train":
            c, s = cos(self.yaw), sin(self.yaw)
            world_from_base = np.eye(4)
            world_from_base[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            world_from_base[:3, 3] = self.base
            extrinsic, frame = np.linalg.solve(world_from_base, _CAMERA), "base"
        return {
            "instruction": "Place a payload on the workstation, then close the slider.",
            "proprioception": {"base": self.base.copy(), "arm": self.ee.copy()},
            "cameras": {
                "overhead": {
                    "rgb": rgb,
                    "depth": depth,
                    "frame": frame,
                    "intrinsics": _INTRINSICS,
                    "extrinsics": extrinsic,
                }
            },
        }

    def close(self):
        pass


class FixtureAdapter(AlphaGymEnvBackend):
    @property
    def clock(self):
        return {"sim_step": getattr(self, "_controls", 0), "sim_time_s": 0.05 * getattr(self, "_controls", 0)}


@pytest.mark.parametrize("env_id", BENCHMARKS)
def test_household_gate_on_public_alphagym_fixture(env_id, monkeypatch, tmp_path):
    task, native_split = BENCHMARKS[env_id]

    def make_env(selected, *, task, split, instance=None):
        assert selected == env_id and task == BENCHMARKS[env_id][0] and split == native_split
        arms = ("right",) if env_id == "benchmark.robocasa365" else ("left", "right")
        return MobileFixtureEnv(split, instance, arms)

    @contextmanager
    def worker(module, simulator, **_):
        assert module.endswith(".alphagym_env")
        backend = FixtureAdapter(make_env, env_id, task, {}, {"commit": _COMMIT}, mobile_household=True)
        try:
            yield backend
        finally:
            backend.close()

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": env_id, "source_commit": _COMMIT, "mobile_household": True},
        "tools": {"profile": "mobile-household", "exclude": ["segment"]},
        "runtime": {"max_calls": 32, "max_controls": 1600, "max_controls_per_call": 350, "risk_budget": 20},
        "cases": [
            {
                "id": "development-fixture",
                "partition": "development",
                "task_id": task,
                "seed": 0,
                "instance": 0,
                "native_split": native_split,
            }
        ],
    }
    recipe = {
        "arm": "right",
        "approach": _view([0.88, 0, 0], standoff_m=0.55),
        "blocked_route": _view([0, 0.92, 0], standoff_m=0.55),
        "open": _view(_HANDLE, mechanism="slider", direction=[0, 1, 0], distance_m=0.14),
        "object": _view(_PAYLOAD),
        "carry": _view([1.23, 0, 0], standoff_m=0.55),
        "destination": _view(_DESTINATION, relation="on"),
        "close": _view(_HANDLE + [0, 0.14, 0], mechanism="slider", direction=[0, -1, 0], distance_m=0.14),
    }
    report = qualify(config, recipe, tmp_path / "recorded", "development-fixture")
    assert report["qualified"], report["cases"]
    assert report["same_reset"]
    nominal, blocked, stale, missed = report["cases"]
    assert nominal["native_score"]["success"]
    assert blocked["checks"][-1]["reason"] == "route_blocked" and blocked["controls"] == 0
    assert blocked["native_score"]["scored"] is (native_split != "train")
    assert any(check["reason"] == "stale_or_unknown_target" and not check["controls"] for check in stale["checks"])
    assert any(check["reason"] == "forced_grasp_miss" and check["controls"] for check in missed["checks"])
    assert {row["case_id"] for row in report["cases"]} == report["reset_witnesses"].keys()


def test_startup_audit_keeps_missing_worker_reason(monkeypatch, tmp_path):
    def unavailable(config, *_, **__):
        assert config["tools"]["include"] == ["torso_move"]
        raise RuntimeError("Pinned Isaac worker is unavailable")

    monkeypatch.setattr(qualify_mobile_household, "run_campaign", unavailable)
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "benchmark.behavior_1k", "mobile_household": True},
        "tools": "mobile-household",
        "cases": [
            {
                "id": "behavior-startup",
                "partition": "development",
                "task_id": "bringing_water",
                "native_split": "train",
                "seed": 0,
                "instance": 0,
            }
        ],
    }
    output = tmp_path / "audit"
    report = qualify(
        config, {"open": {"torso_delta_m": 0.12}}, output, "behavior-startup", ("nominal",), audit_startup=True
    )
    assert report == read_json(output / "qualification.json")
    assert report["startup_error"] == "Pinned Isaac worker is unavailable"
    assert report["qualified"] is False


def test_torso_and_wrist_preparations_precede_fresh_fixture_grounding():
    class Port:
        finished = False

        def __init__(self):
            self.calls = []

        def observe(self):
            return {"observation": {"robot": {"right": {"ee_pose_wxyz": [0.3, 0.5, 0.6, 1, 0, 0, 0]}}}}

        def call(self, tool, args):
            self.calls.append((tool, args))
            evidence = {"target": f"ref-{len(self.calls)}", "observed_handle_delta_m": [0.12, 0, 0]}
            probes = [{"predicate": "ee_at", "result": "met"}] if tool == "ee_move" else []
            return {
                "receipt": {
                    "status": "ok",
                    "execution": {"evidence": evidence, "controls": int(tool != "project_target")},
                    "verification": {"checks": probes},
                }
            }

    recipe = {
        "arm": "right",
        "open": {
            **_view(_HANDLE),
            "torso_delta_m": 0.12,
            "wrist_rotation_rad": [0, -1.57, 0],
            "mechanism": "slider",
            "direction": [1, 0, 0],
            "distance_m": 0.12,
        },
    }
    port = Port()
    qualify_mobile_household.HouseholdTrial(port, recipe)._actuate("open")
    assert [tool for tool, _ in port.calls] == ["torso_move", "ee_move", "project_target", "actuate"]
    assert port.calls[1][1]["position"] == [0.3, 0.5, 0.6]
    assert port.calls[-1][1]["fixture_ref"] == "ref-3"
