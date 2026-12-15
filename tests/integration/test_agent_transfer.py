import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.backends import behavior, robocasa
from alpha_agent.rigo.app.behavior_stock import evaluate_stock
from alpha_agent.rigo.core.errors import ControlAbort
from alpha_agent.rigo.recording import validate_bundle
from alpha_agent.rigo.runtime.session.options import SessionLimits
from alpha_agent.rigo.runtime.tools.providers.rldx import RLDXProvider


def test_robocasa_maps_native_actions_depth_observations_and_horizon():
    class NativeGym:
        def __init__(self):
            self.seen = []
            self.unwrapped = SimpleNamespace(env=SimpleNamespace(sim=object()))

        def reset(self, seed):
            self.seed = seed
            raw = {
                "annotation.human.task_description": "open the drawer",
                "fixture_world_pose": np.ones(7),
                "state.gripper_qpos": np.zeros(2),
                "state.base_position": np.zeros(3),
                "state.base_rotation": np.array([0, 0, 0, 1]),
                "state.end_effector_position_relative": np.zeros(3),
                "state.end_effector_rotation_relative": np.array([0, 0, 0, 1]),
            }
            for camera in robocasa.CAMERAS:
                raw[f"video.{camera}"] = np.zeros((3, 4, 3), dtype=np.uint8)
                raw[f"video.{camera}_depth"] = np.full((3, 4, 1), 0.25)
            self.raw = raw
            return raw, {}

        def step(self, action):
            self.seen.append(action)
            return self.raw, 0, False, False, {"success": False}

    native = NativeGym()

    def create(name, *, split, camera_depths):
        assert (name, split, camera_depths) == ("robocasa/OpenDrawer", "pretrain", True)
        return native

    camera = SimpleNamespace(
        get_real_depth_map=lambda _, depth: 2 * depth,
        get_camera_intrinsic_matrix=lambda *_: np.eye(3),
        get_camera_extrinsic_matrix=lambda *_: np.eye(4),
    )
    registry = SimpleNamespace(ATOMIC_TASK_DATASETS={"OpenDrawer": {"horizon": 2}}, COMPOSITE_TASK_DATASETS={})
    adapter = robocasa.RoboCasaAdapter(
        {}, gym=SimpleNamespace(make=create), codec=lambda x: {"native": x}, camera_utils=camera, registry=registry
    )
    observation = adapter.reset({"id": "case", "task_id": "OpenDrawer", "split": "pretrain", "seed": 8})
    assert native.seed == 8
    assert set(observation) == {"instruction", "proprio", "cameras"}
    assert observation["cameras"][robocasa.CAMERAS[0]]["depth"].shape == (3, 4)
    assert np.all(observation["cameras"][robocasa.CAMERAS[0]]["depth"] == 0.5)
    action = np.linspace(0, 1, 12)
    adapter.step_native(action)
    adapter.step_native(action)
    assert np.array_equal(native.seen[0]["native"], action)
    assert adapter.score() == {"success": False, "terminated": False, "truncated": True, "controls": 2}
    with pytest.raises(RuntimeError, match="already finished"):
        adapter.step_native(action)


def test_robocasa_ee_control_uses_native_scaling_and_no_step_on_reached():
    adapter = object.__new__(robocasa.RoboCasaAdapter)
    state = {
        "base_position": np.array([1.0, 2.0, 0.0]),
        "base_rotation": np.array([0.0, 0.0, 0.0, 1.0]),
        "end_effector_position_relative": np.zeros(3),
        "end_effector_rotation_relative": np.array([0, 0, 0, 1]),
    }
    limits = np.array([0.05] * 3 + [0.5] * 3)
    controller = SimpleNamespace(output_min=-limits, output_max=limits, input_min=-np.ones(6), input_max=np.ones(6))
    adapter._state = state.__getitem__
    adapter._part = lambda _: controller
    adapter._grip = 1.0
    adapter._steps = 0
    adapter._terminated = adapter._truncated = False
    actions = []

    def step(action):
        actions.append(action)
        state["end_effector_position_relative"] += action[:3] * limits[:3]
        adapter._steps += 1

    adapter.step_native = step
    assert adapter._ee({"position": [1.10, 2, 0], "arm": "arm"}, 5)
    assert 1 <= len(actions) < 5
    assert actions[0][0] == 1.0
    assert all(action[6] == 1.0 for action in actions)
    assert not adapter._ee({"position": [8, 2, 0], "arm": "right"}, len(actions))


@pytest.fixture
def stock_behavior_wire(tmp_path, monkeypatch):
    pytest.importorskip("websockets.sync.server")
    pytest.importorskip("msgpack")
    # A simulated upstream client exercises the actual child process and websocket contract.
    # The official evaluator itself is exercised by the native runtime smoke.
    root = tmp_path / "source"
    module = root / "OmniGibson" / "omnigibson" / "eval"
    module.mkdir(parents=True)
    (module / "eval.py").write_text("""
import json
import os
from pathlib import Path
import sys
import msgpack
import numpy as np
from websockets.sync.client import connect
from alpha_agent.rigo.backends.behavior import _CAMERAS, _array_for_msgpack, _msgpack_numpy
args = sys.argv[1:]
port = args[args.index("--port") + 1]
output = Path(args[args.index("--output-dir") + 1])
mode = os.environ.get("RIGO_TEST_BEHAVIOR_WIRE_MODE", "hold")
raw = {"robot_r1::proprio": np.zeros((1, 61), dtype=np.float32), "task_id": 99, "secret": "hidden"}
raw["robot_r1::proprio"][0, [23, 48]] = 1
raw["robot_r1::cam_rel_poses"] = np.tile([0, 0, 0, 0, 0, 0, 1], (1, 3)).astype(np.float32)
for name, size, focal in _CAMERAS.values():
    raw[f"robot_r1::{name}::rgb"] = np.zeros((1, size, size, 3), dtype=np.uint8)
    raw[f"robot_r1::{name}::depth_linear"] = np.ones((1, size, size), dtype=np.float32)
with connect(f"ws://127.0.0.1:{port}") as socket:
    assert msgpack.unpackb(socket.recv()) == {}
    socket.send(msgpack.packb({"reset": True}))
    if mode == "timeout":
        socket.recv()
    for step in range(2):
        socket.send(msgpack.packb(raw, default=_array_for_msgpack))
        response = msgpack.unpackb(socket.recv(), raw=False, object_hook=_msgpack_numpy)
        assert response["action"].shape == (1, 23)
        assert (response["action"][0, :3] == 0).all()
        if mode != "hold":
            assert response["action"][0, 22] == 1
            raw["robot_r1::proprio"][0, 49:51] = [0.04, 0.04]
        if mode == "child_error" and step == 0:
            sys.exit(4)
for directory in ("json", "videos"):
    (output / directory).mkdir()
name = "turning_on_radio_311_0"
(output / "videos" / (name + ".mp4")).write_bytes(b"fixture")
(output / "json" / (name + ".json")).write_text(json.dumps({
    "task": "turning_on_radio", "instance_id": (312 if mode == "wrong_case" else 311),
    "rollout_id": 0, "success": mode != "hold",
    "q_score": {"final": 0.25}, "time": {"normalized_time": 1.5},
    "normalized_agent_distance": {"base": 0.5, "left": 0.2, "right": 0.6}, "steps": 2,
}))
""")
    catalog = root / "docs" / "challenge" / "task_data.json"
    catalog.parent.mkdir(parents=True)
    instruction = "Turn on the radio receiver that's on the table in the living room."
    catalog.write_text(json.dumps({"tasks": [{"id": "turning_on_radio", "instruction": instruction}]}))
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "OmniGibson", "docs"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Alpha Agent",
            "-c",
            "user.email=ci@example.test",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(behavior, "BEHAVIOR_REVISION", revision)
    repo = Path(__file__).resolve().parents[2]
    config = {
        "runtime_python": sys.executable,
        "source_root": str(root),
        "evaluation_timeout": 10,
        "env": {"PYTHONPATH": os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", "")))},
    }
    case = {"id": "radio-10", "task_id": "turning_on_radio", "split": "public_test", "instance": 10, "seed": 0}
    return config, case, instruction, revision, catalog


def test_behavior_bridge_runs_stock_wire_and_loads_native_score(tmp_path, stock_behavior_wire):
    config, case, instruction, revision, catalog = stock_behavior_wire

    def policy(observation, tools, history):
        assert set(observation) == {"id", "instruction", "proprio", "cameras"}
        assert observation["instruction"] == instruction
        assert observation["cameras"]["head"]["frame"] == "base"
        assert np.allclose(observation["cameras"]["head"]["camera_to_world"], np.diag([1, -1, -1, 1]))
        assert {tool["name"] for tool in tools} == {"focus_view", "gripper_set", "base_move"}
        return None

    output = tmp_path / "native"
    result = behavior.evaluate_native(
        config, case, policy, output=output, profile="motion", max_calls=1, max_controls=5
    )
    assert result["status"] == "completed"
    assert (result["controls"], result["held_controls"], result["native_controls"]) == (0, 2, 2)
    assert result["score"]["partial"] == 0.25
    assert result["score"]["normalized_eef_distance"] == pytest.approx(0.4)
    args = json.loads((output / "command.json").read_text())
    assert "--max-steps" not in args
    assert "--write-video" in args
    native_identity = json.loads((output / "runtime.json").read_text())
    assert native_identity["commit"] == revision
    catalog.write_text(catalog.read_text() + "\n")
    with pytest.raises(ValueError, match="needs clean tracked source"):
        behavior._native_identity(config)


def _verified_gripper_policy(observation, tools, history):
    assert "secret" not in observation and "task_id" not in observation
    assert observation["robot"]["right"]["frame"] == "base"
    if history:
        assert observation["id"] != history[0]["observation"]["id"]
        assert observation["robot"]["right"]["gripper_width_m"] == pytest.approx(0.08)
        return None
    return {"tool": "gripper_set", "args": {"arm": "right", "width_m": 0.08}}


def test_verified_stock_behavior_dispatches_and_seals_native_evidence(tmp_path, stock_behavior_wire):
    config, case, _, revision, _ = stock_behavior_wire
    config["env"]["RIGO_TEST_BEHAVIOR_WIRE_MODE"] = "success"
    output = tmp_path / "verified"
    limits = SessionLimits(max_calls=2, max_controls=2, max_controls_per_call=1)
    result = evaluate_stock(config, case, _verified_gripper_policy, output=output, profile="motion", limits=limits)

    assert result["status"] == "completed"
    assert (result["controls"], result["held_controls"], result["native_controls"]) == (1, 1, 2)
    assert result["score"]["success"] is True
    assert result["score"]["partial"] == 0.25
    assert result["history"][0]["receipt"]["verification"]["verdict"] == "met"
    assert result["evaluator_annex"]["turns"][0]["native_score"]["scored"] is False
    assert result["score"] == result["evaluator_annex"]["native_score"]
    assert json.loads((output / "result.json").read_text())["score"] == result["score"]
    assert json.loads((output / "evaluator-annex.json").read_text())["native_score"] == result["score"]
    identity = json.loads((output / "native" / "runtime.json").read_text())
    assert (identity["runner"], identity["commit"]) == ("behavior-stock-websocket", revision)
    assert validate_bundle(output)["valid"]

    def legacy_policy(observation, tools, history):
        if not history:
            return {"id": "open", "tool": "gripper_set", "args": {"arm": "right", "width_m": 0.08}}
        return None

    legacy = behavior.evaluate_native(
        config,
        case,
        legacy_policy,
        output=tmp_path / "legacy",
        profile="motion",
        max_calls=2,
        max_controls=2,
        max_controls_per_call=1,
    )
    for key in ("controls", "held_controls", "native_controls", "score"):
        assert result[key] == legacy[key]


@pytest.mark.parametrize(("mode", "message"), [("wrong_case", "frozen case"), ("child_error", "status 4")])
def test_verified_stock_behavior_preserves_unscored_failure(tmp_path, stock_behavior_wire, mode, message):
    config, case, _, _, _ = stock_behavior_wire
    config["env"]["RIGO_TEST_BEHAVIOR_WIRE_MODE"] = mode
    output = tmp_path / "verified"
    limits = SessionLimits(max_calls=2, max_controls=2, max_controls_per_call=1)
    with pytest.raises(RuntimeError, match=message):
        evaluate_stock(config, case, _verified_gripper_policy, output=output, profile="motion", limits=limits)
    assert json.loads((output / "result.json").read_text())["score"] is None
    assert json.loads((output / "evaluator-annex.json").read_text())["native_score"] is None
    assert not json.loads((output / "manifest.json").read_text())["complete"]


def test_verified_stock_behavior_stop_does_not_drain_horizon(tmp_path, stock_behavior_wire):
    config, case, _, _, _ = stock_behavior_wire
    output = tmp_path / "verified"
    stopped = False

    def policy(observation, tools, history):
        nonlocal stopped
        stopped = True
        return _verified_gripper_policy(observation, tools, history)

    with pytest.raises(ControlAbort, match="operator_stop"):
        evaluate_stock(
            config, case, policy, output=output, profile="motion", limits=SessionLimits(), cancelled=lambda: stopped
        )
    assert json.loads((output / "result.json").read_text())["reason"] == "operator_stop"
    assert not list((output / "native").glob("json/*.json"))


def test_verified_stock_behavior_times_out_without_a_native_score(tmp_path, stock_behavior_wire):
    config, case, _, _, _ = stock_behavior_wire
    config["evaluation_timeout"] = 0.5
    config["env"]["RIGO_TEST_BEHAVIOR_WIRE_MODE"] = "timeout"
    output = tmp_path / "verified"
    with pytest.raises(TimeoutError, match="wall-time budget"):
        evaluate_stock(config, case, _verified_gripper_policy, output=output, profile="motion", limits=SessionLimits())
    assert json.loads((output / "evaluator-annex.json").read_text())["native_score"] is None
    assert not json.loads((output / "manifest.json").read_text())["complete"]


def test_rldx_uses_pinned_provider_history_and_native_action_order():
    calls = []
    session_resets = []

    def predict(observation, options, *, session_id):
        calls.append((observation, options, session_id))
        widths = {
            "end_effector_position": 3,
            "end_effector_rotation": 3,
            "gripper_close": 1,
            "base_motion": 4,
            "control_mode": 1,
        }
        return {
            f"action.{key}": np.full((1, 2, width), index / 10) for index, (key, width) in enumerate(widths.items())
        }

    facade = SimpleNamespace(
        get_modality_config=lambda: {"video_delta_indices": [-2, 0], "hist_maxlen": 4},
        predict=predict,
        reset_session=lambda *, session_id: session_resets.append(session_id),
    )
    loads = []

    def load():
        loads.append(True)
        return facade

    provider = RLDXProvider(load, controls_per_chunk=2, identity={})
    provider.reset()
    assert loads == []

    def frame(value):
        return {
            **{f"state.{key}": np.array([value, value + 1]) for key in robocasa._PROPRIO},
            **{f"video.{key}": np.full((256, 256, 3), value, dtype=np.uint8) for key in robocasa.CAMERAS},
            "sim_object_labels": ["private"],
        }

    provider.begin(frame(1), "pull the drawer")
    first = provider.next_action()
    assert loads == [True]
    assert calls[0][1] == {"reset_memory": [True]}
    assert np.allclose(first, [0] * 3 + [0.1] * 3 + [0.2] + [0.3] * 4 + [0.4])
    provider.record(frame(2))
    provider.next_action()
    provider.record(frame(3))
    provider.begin(frame(3), "pull the drawer")
    provider.next_action()
    obs, options, session = calls[-1]
    assert session == session_resets[0]
    assert options == {"reset_memory": [False]}
    assert "sim_object_labels" not in obs
    assert obs[f"video.{robocasa.CAMERAS[0]}"][0, :, 0, 0, 0].tolist() == [1, 3]
    assert obs["state.base_position"].shape == (1, 1, 2)
    assert obs["annotation.human.task_description"] == ["pull the drawer"]
    provider.begin(frame(4), "close the door")
    provider.next_action()
    assert calls[-1][1] == {"reset_memory": [True]}


def test_behavior_public_goal_and_development_budget(tmp_path):
    catalog = tmp_path / "docs/challenge/task_data.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_text(json.dumps({"tasks": [{"id": "freeze_fruit", "name": "Freeze Fruit"}]}))
    bddl = tmp_path / "bddl3/bddl/activity_definitions/freeze_fruit/problem0.bddl"
    bddl.parent.mkdir(parents=True)
    bddl.write_text(
        "(define (problem fruit-0)\n(:init (inside truth hidden))\n"
        "(:goal (and (frozen banana.n.02_1))) ; discarded note\n)"
    )
    instruction = behavior._public_instruction({"task_id": "freeze_fruit"}, tmp_path)
    assert instruction == "Freeze Fruit. Public goal definition (:goal (and (frozen banana.n.02_1)))"
    config = {"development_max_steps": 2}
    case = {"task_id": "freeze_fruit", "split": "public_test", "instance": 10}
    command = behavior.native_command(config, case, tmp_path)
    assert command[command.index("--max-steps") + 1] == "2"
    with pytest.raises(ValueError, match="only for development"):
        behavior.native_command(config, {**case, "instance": 0}, tmp_path)
