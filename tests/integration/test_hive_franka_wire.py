"""Loopback-only HIVE step contract against AlphaGym's actual ActionSpec."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
import json
from threading import Event, Thread

import numpy as np
import pytest

from alpha_agent.rigo.evaluation.hive import franka_policy

pytestmark = [pytest.mark.policy_wire, pytest.mark.cross_repo]


@pytest.fixture
def contract():
    from alpha_gym.core import contracts as gym
    from hive import serving
    from hive.data.spec import DUAL_FRANKA as spec
    from hive.wire import FRANKA_ACTION as action

    description = serving.LearnedPolicySpec(
        "fixture.dual_franka",
        "fixture/v1",
        "a" * 64,
        "hive.dual_franka/v1",
        ("dual_franka",),
        (*spec.camera_keys, spec.state_key),
        ("prompt",),
        "ActionChunk",
        action,
        "joint",
        20,
        1,
        1,
        1,
    )
    return serving.handshake(description, False), gym.ActionSpec(action, (18,), "float32", "joint")


def _sensors():
    cameras = {}
    # Asymmetric patterns catch flips, rotations, camera swaps and RGB/BGR bugs.
    for index, camera in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), 1):
        image = np.zeros((24, 32, 3), np.uint8)
        image[:12, :16] = (index * 30, 10, 20)
        cameras[camera] = {"rgb": image, "depth": "private"}
    return {
        "cameras": cameras,
        "proprioception": np.arange(16),
        "instruction": "move",
        "scene_seed": "private",
        "program": "private",
    }


@contextmanager
def _endpoint(monkeypatch, metadata, respond):
    from openpi_client import msgpack_numpy as codec
    from websockets.exceptions import ConnectionClosed as closed
    from websockets.sync.server import serve

    def handler(ws):
        with suppress(closed):
            ws.send(codec.packb(metadata))
            for message in ws:
                actions = respond(codec.unpackb(message))
                ws.send(codec.packb({"actions": actions}))

    with serve(handler, "127.0.0.1", 0, compression=None) as listener:
        server = Thread(target=listener.serve_forever, daemon=True)
        server.start()
        try:
            monkeypatch.setenv("RIGO_HIVE_FRANKA_URL", f"ws://127.0.0.1:{listener.socket.getsockname()[1]}")
            monkeypatch.delenv("RIGO_HIVE_FRANKA_METADATA", raising=False)
            monkeypatch.setenv("RIGO_HIVE_FRANKA_TIMEOUT_S", "3")
            yield
        finally:
            listener.shutdown()
            server.join(timeout=2)


def test_step_stream_pins_identity_and_hides_private_inputs(monkeypatch, contract):
    metadata, spec = contract
    frames = []

    def respond(frame):
        frames.append(frame)
        return np.arange(18, dtype=np.float32)[None, :]

    with _endpoint(monkeypatch, metadata, respond), closing(franka_policy()) as policy:
        with pytest.raises(RuntimeError, match="reset"):
            policy(_sensors(), {}, spec)
        policy.reset()
        for _ in range(2):
            action = policy(_sensors(), {"score": True}, spec)
            np.testing.assert_array_equal(action, np.arange(18))
            assert action.dtype == np.float32
        policy.reset()
        policy(_sensors(), {}, spec)
        assert [frame["control_step"] for frame in frames] == [0, 1, 0]
        assert frames[0]["episode_id"] == frames[1]["episode_id"] != frames[2]["episode_id"]
        for frame in frames:
            assert set(frame) == {*metadata["observations"], "prompt", "control_step", "episode_id"}
            assert frame["observation.state"].dtype == np.float32
            for index, name in enumerate(metadata["observations"][:3], 1):
                assert frame[name].shape == (256, 256, 3)
                np.testing.assert_array_equal(frame[name][0, 0], [index * 30, 10, 20])
                np.testing.assert_array_equal(frame[name][-1, -1], [0, 0, 0])
        metadata["checkpoint_sha256"] = "b" * 64
        policy.identity["checkpoint_sha256"] = "b" * 64
        with pytest.raises(ValueError, match="identity changed"):
            policy.reset()
        assert len(frames) == 3


def test_reject_pin_before_inference(monkeypatch, contract, tmp_path):
    metadata, _ = contract
    path = tmp_path / "reviewed.json"
    path.write_text(json.dumps({**metadata, "revision": "reviewed"}))
    with _endpoint(monkeypatch, metadata, lambda frame: pytest.fail("must not send frames")):
        monkeypatch.setenv("RIGO_HIVE_FRANKA_METADATA", str(path))
        with pytest.raises(ValueError, match="identity changed"):
            franka_policy()
        monkeypatch.setenv("RIGO_HIVE_FRANKA_URL", "ws://example.invalid:9000")
        with pytest.raises(ValueError, match="loopback"):
            franka_policy()


@pytest.mark.parametrize("actions", [np.zeros(17), np.full(18, np.nan), np.zeros((2, 18))])
def test_malformed_step_ends_stream(monkeypatch, contract, actions):
    metadata, spec = contract
    with _endpoint(monkeypatch, metadata, lambda frame: actions), closing(franka_policy()) as policy:
        policy.reset()
        with pytest.raises(ValueError, match="actions"):
            policy(_sensors(), {}, spec)
        with pytest.raises(RuntimeError, match="reset"):
            policy(_sensors(), {}, spec)


@pytest.mark.parametrize("cancel", [True, False])
def test_timeout_and_cancellation_never_deliver_late_actions(monkeypatch, contract, cancel):
    metadata, spec = contract
    started, release = Event(), Event()

    def respond(frame):
        started.set()
        release.wait(timeout=3)
        return np.zeros(18)

    with _endpoint(monkeypatch, metadata, respond):
        if not cancel:
            monkeypatch.setenv("RIGO_HIVE_FRANKA_TIMEOUT_S", "0.25")
        with closing(franka_policy()) as policy, ThreadPoolExecutor(max_workers=1) as worker:
            policy.reset()
            result = worker.submit(policy, _sensors(), {}, spec)
            try:
                assert started.wait(timeout=2)
                if cancel:
                    from websockets.exceptions import ConnectionClosed

                    policy.close()
                    with pytest.raises((ConnectionClosed, RuntimeError)):
                        result.result(timeout=2)
                else:
                    assert isinstance(result.exception(timeout=2), TimeoutError)
                with pytest.raises(RuntimeError, match="reset"):
                    policy(_sensors(), {}, spec)
            finally:
                release.set()


def test_only_selected_hive_tool_runs_one_native_sim_tick(monkeypatch, contract):
    import alpha_gym as gym
    from alpha_agent.rigo.evaluation.learned import PolicyOnly, TOOLS
    from hive.eval.envs.dual_franka import CAMERAS

    def hold(frame):
        state = frame["observation.state"]
        return np.r_[state[:8], 20.0, state[8:], 20.0].astype(np.float32)

    case = gym.resolve_case(
        "dual_franka",
        task="composition/train_pair_00",
        instance=0,
        control_mode="position",
        cameras=CAMERAS,
        max_episode_steps=1,
    )
    with _endpoint(monkeypatch, contract[0], hold), gym.make_env(case) as env:
        with closing(PolicyOnly().step_policy(None, [TOOLS["hive_franka"]()])) as policy:
            sensors, _ = env.reset()
            policy.reset()
            action = policy(sensors, {}, env.action_spec)
            _, _, terminated, truncated, info = env.step(action)
            assert action.shape == (18,) and truncated and not terminated
            assert info["control_step"] == 1 and info["program"]["success"] is False


def test_franka_preflight_checks_config_offline(monkeypatch, contract, tmp_path):
    import sys
    from websockets.sync import client
    from alpha_agent.rigo.evaluation.learned import HiveFranka

    monkeypatch.setattr(client, "connect", lambda *args, **kwargs: pytest.fail("preflight connected"))
    monkeypatch.delenv("RIGO_HIVE_FRANKA_URL", raising=False)
    monkeypatch.delenv("RIGO_HIVE_FRANKA_METADATA", raising=False)
    tool = HiveFranka()
    with pytest.raises(ValueError, match="RIGO_HIVE_FRANKA_URL"):
        tool.preflight()
    monkeypatch.setenv("RIGO_HIVE_FRANKA_URL", "ws://example.invalid:8765")
    with pytest.raises(ValueError, match="loopback"):
        tool.preflight()
    monkeypatch.setenv("RIGO_HIVE_FRANKA_URL", "ws://localhost:8765")
    for timeout in ("-1", "0", "nan", "inf", "bad"):
        monkeypatch.setenv("RIGO_HIVE_FRANKA_TIMEOUT_S", timeout)
        with pytest.raises(ValueError, match="RIGO_HIVE_FRANKA_TIMEOUT_S"):
            tool.preflight()
    monkeypatch.setenv("RIGO_HIVE_FRANKA_TIMEOUT_S", "2")
    tool.preflight()
    path = tmp_path / "policy.json"
    monkeypatch.setenv("RIGO_HIVE_FRANKA_METADATA", str(path))
    with pytest.raises(ValueError, match="RIGO_HIVE_FRANKA_METADATA"):
        tool.preflight()
    metadata, _ = contract
    for override in ({"action_dim": 7}, {"control_hz": 10}, {"output_mode": "raw_chunk"}, {"diagnostic": True}):
        path.write_text(json.dumps({**metadata, **override}))
        with pytest.raises(ValueError, match="RIGO_HIVE_FRANKA_METADATA"):
            tool.preflight()
    path.write_text(json.dumps(metadata))
    tool.preflight()
    monkeypatch.setitem(sys.modules, "hive.wire", None)
    with pytest.raises(ValueError, match="hive.wire"):
        tool.preflight()
