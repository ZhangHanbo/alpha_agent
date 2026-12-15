from threading import Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.backends.libero import LiberoBackend, _hive_settings
from alpha_agent.rigo.runtime.tools.providers.hive_pi import HivePiActuator, LiberoActionLimits, LocalWebsocketPolicy


def observation():
    return {
        "image": np.zeros((8, 12, 3), dtype=np.uint8),
        "wrist_image": np.ones((8, 12, 3), dtype=np.uint8),
        "state": [0, 0, 0.1, 0, 0, 0, 0.04, -0.04],
        "control_step": 0,
        "episode_id": "case",
        "fault_schedule": ["private"],
    }


def params(**updates):
    return LiberoActionLimits(
        **{
            "lower_m": (-0.25, -0.25, 0.0),
            "upper_m": (0.25, 0.25, 0.4),
            "translation_scale_m": (0.05, 0.05, 0.05),
            "control_hz": 20,
            "max_speed_mps": 0.5,
            **updates,
        }
    )


class Policy:
    def __init__(self, result):
        self.result = result
        self.requests = []

    def infer(self, observation, *, timeout_s):
        self.requests.append((observation, timeout_s))
        return self.result


class NativeProbe:
    def __init__(self, position=(0.0, 0.0, 0.1)):
        self.position = np.array(position)
        self.commands = []

    def current_position(self):
        return self.position

    def step(self, action, deadline):
        self.commands.append((action.copy(), deadline))
        self.position += action[:3] * 0.05
        return False


def act(actuator, probe, *, envelope=None, lease=None, max_controls=3, sample=None):
    return actuator.execute(
        observation() if sample is None else sample,
        "Reach toward the block",
        max_controls=max_controls,
        envelope={} if envelope is None else envelope,
        lease={"expires_monotonic": 12, "stop_mode": "hold"} if lease is None else lease,
        step=probe.step,
        current_position=probe.current_position,
    )


def test_hive_and_openpi_dialects_share_a_bounded_action_prefix():
    action = [0.2, 0.0, 0.0, 0, 0, 0, -1]
    for protocol in ("hive", "openpi"):
        policy, probe = Policy({"actions": [action] * 4}), NativeProbe()
        actuator = HivePiActuator(policy, params(), protocol=protocol, clock=lambda: 10)
        result = act(actuator, probe, envelope={"max_controls": 2, "max_speed_mps": 0.25})
        assert result == {"status": "ok", "controls": 2, "evidence": {"prediction_controls": 4}}
        assert np.allclose([command for command, _ in probe.commands], [action] * 2)
        request, timeout_s = policy.requests[0]
        assert request["prompt"] == "Reach toward the block"
        assert 0 < timeout_s < 2
        if protocol == "hive":
            assert set(request) == {"image", "wrist_image", "state", "prompt", "control_step", "episode_id"}
            assert request["state"].dtype == np.float32
        else:
            assert set(request) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
            assert request["observation/state"].shape == (8,)


@pytest.mark.parametrize(
    "prediction",
    [
        {"actions": [[0, 0, 0, 0, 0, 0, -1], [1.1, 0, 0, 0, 0, 0, -1]]},
        {"actions": [[0, 0, 0, 0, 0, 0, -1], [np.nan, 0, 0, 0, 0, 0, -1]]},
        {"actions": [0] * 8},
        {"actions": [["0"] * 7]},
        {"actions": [0] * 7, "raw_actions": [0, 0, 1.5, 0, 0, 0, 0]},
        {"actions": [0] * 7, "raw_actions": [0, 0, 0.1, 0, 0, 0, 0]},
        {"unexpected": [0]},
    ],
)
def test_malformed_or_server_clipped_chunk_dispatches_no_native_commands(prediction):
    probe = NativeProbe()
    actuator = HivePiActuator(Policy(prediction), params(), clock=lambda: 10)
    result = act(actuator, probe, max_controls=1)
    assert result == {
        "status": "failed",
        "controls": 0,
        "reason": "envelope_abort",
        "evidence": {"envelope_violation": "invalid_policy_action"},
    }
    assert probe.commands == []


def test_speed_workspace_and_force_limits_fail_before_actuation():
    move = [0.4, 0, 0, 0, 0, 0, -1]
    probe = NativeProbe((0.22, 0.0, 0.1))
    policy = Policy({"actions": [move] * 2})
    actuator = HivePiActuator(policy, params(), clock=lambda: 10)
    assert act(actuator, probe, envelope={"max_speed_mps": 0.2})["evidence"] == {"envelope_violation": "speed_limit"}
    assert act(actuator, probe, max_controls=1)["evidence"] == {"envelope_violation": "workspace_limit"}
    before = len(policy.requests)
    assert act(actuator, probe, envelope={"max_force_n": 20}) == {
        "status": "failed",
        "controls": 0,
        "reason": "unsupported_envelope",
    }
    force_bounded = HivePiActuator(policy, params(native_force_limit_n=30), clock=lambda: 10)
    assert act(force_bounded, probe, envelope={"max_force_n": 20})["evidence"] == {"envelope_violation": "force_limit"}
    assert len(policy.requests) == before
    assert probe.commands == []


def test_single_action_and_certified_force_can_use_native_terminal_callback():
    probe = NativeProbe()
    actuator = HivePiActuator(Policy({"actions": np.zeros(7)}), params(native_force_limit_n=10), clock=lambda: 10)
    assert act(actuator, probe, envelope={"max_force_n": 20})["controls"] == 1
    assert len(probe.commands) == 1


def test_late_inference_result_and_invalid_observation_never_actuate():
    class SlowPolicy(Policy):
        def infer(self, observation, *, timeout_s):
            value = super().infer(observation, timeout_s=timeout_s)
            clock[0] = 12
            return value

    clock = [10]
    probe = NativeProbe()
    policy = SlowPolicy({"actions": [0] * 7})
    actuator = HivePiActuator(policy, params(), clock=lambda: clock[0])
    invalid = act(actuator, probe, sample={**observation(), "state": [0] * 9})
    assert invalid["reason"] == "invalid_policy_observation"
    late = act(actuator, probe)
    assert late["reason"] == "motion_lease_expired" and late["controls"] == 0
    assert len(policy.requests) == 1
    assert probe.commands == []


def test_per_tick_workspace_check_uses_current_measurement_and_stops_remaining_chunk():
    class DriftingProbe(NativeProbe):
        def step(self, action, deadline):
            super().step(action, deadline)
            self.position[0] = 0.249
            return False

    probe = DriftingProbe()
    actuator = HivePiActuator(Policy({"actions": [[0.2, 0, 0, 0, 0, 0, -1]] * 3}), params(), clock=lambda: 10)
    outcome = act(actuator, probe)
    assert outcome == {
        "status": "failed",
        "controls": 1,
        "reason": "envelope_abort",
        "evidence": {"envelope_violation": "workspace_unverified"},
    }
    assert len(probe.commands) == 1


@pytest.mark.parametrize(
    "endpoint",
    [
        "ws://example.org:8000",
        "wss://localhost:8000",
        "ws://localhost",
        "ws://user@localhost:8000",
        "ws://localhost:8000/path",
        "ws://localhost:8000?x=1",
    ],
)
def test_websocket_policy_requires_explicit_loopback_endpoint(endpoint):
    with pytest.raises(ValueError, match="loopback"):
        LocalWebsocketPolicy(endpoint)
    assert LocalWebsocketPolicy("ws://127.0.0.1:8000").endpoint == "ws://127.0.0.1:8000"


@pytest.mark.policy_wire
def test_local_policy_wire_uses_the_openpi_binary_handshake():
    msgpack_numpy = pytest.importorskip("openpi_client.msgpack_numpy")
    websockets = pytest.importorskip("websockets")
    if int(websockets.__version__.split(".")[0]) < 15:
        pytest.skip("bounded policy wire requires websockets>=15")
    from websockets.sync.server import serve

    requests = []

    def respond(connection):
        connection.send(msgpack_numpy.packb({"policy": "wire-test"}))
        requests.append(msgpack_numpy.unpackb(connection.recv(timeout=2)))
        connection.send(msgpack_numpy.packb({"actions": np.zeros((2, 7), dtype=np.float32)}))

    with serve(respond, "127.0.0.1", 0, compression=None) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.socket.getsockname()[1]
            policy = LocalWebsocketPolicy(f"ws://localhost:{port}", expected_metadata={"policy": "wire-test"})
            prediction = policy.infer({"state": np.zeros(8, dtype=np.float32)}, timeout_s=2)
        finally:
            server.shutdown()
            thread.join(timeout=2)

    assert not thread.is_alive()
    assert requests[0]["state"].shape == (8,)
    assert prediction["actions"].shape == (2, 7)


def test_libero_requires_configured_checkpoint_identity_for_vla():
    plain = LiberoBackend({"commit": "libero"}, image_size=96)
    assert "vla_act" not in plain.capabilities
    receipt = plain.execute_bounded("vla_act", {}, max_controls=5, envelope={}, lease={})
    assert receipt == {"status": "failed", "controls": 0, "reason": "unsupported_tool"}
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        _hive_settings(
            {
                "endpoint": "ws://127.0.0.1:8000",
                "max_speed_mps": 0.25,
                "expected_metadata": {"action_contract": "libero.normalized_delta7/v1"},
            }
        )


def test_libero_integrates_vla_only_behind_controller_and_envelope_checks(monkeypatch):
    settings = _hive_settings(
        {
            "endpoint": "ws://127.0.0.1:8000",
            "max_speed_mps": 0.25,
            "expected_metadata": {"action_contract": "libero.normalized_delta7/v1", "checkpoint_sha256": "a" * 64},
        }
    )
    backend = LiberoBackend({"commit": "libero"}, image_size=256, hive_pi=settings)
    assert "vla_act" in backend.capabilities
    assert backend.identity["hive_pi"]["expected_metadata"]["checkpoint_sha256"] == "a" * 64
    controller = SimpleNamespace(
        name="OSC_POSE",
        use_delta=True,
        impedance_mode="fixed",
        control_dim=6,
        input_max=np.ones(6),
        input_min=-np.ones(6),
        output_max=np.r_[[0.05] * 3, [0.5] * 3],
        output_min=np.r_[[-0.05] * 3, [-0.5] * 3],
    )
    robot = SimpleNamespace(controller=controller, action_dim=7, control_freq=20)
    backend.env = SimpleNamespace(robots=[robot], check_success=lambda: False)
    backend._horizon = 100
    backend._controls = 0
    backend._native_done = False
    backend._workspace_origin = np.zeros(3)
    backend._raw = {"robot0_eef_pos": np.array([0.0, 0.0, 0.1]), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0])}
    monkeypatch.setattr(backend, "_hive_observation", observation)
    commands = []

    def step(action):
        commands.append(action.tolist())
        backend._controls += 1

    monkeypatch.setattr(backend, "_step", step)
    policy = Policy({"actions": [[0, 0, 0, 0, 0, 0, -1], [1.1, 0, 0, 0, 0, 0, -1]]})
    monkeypatch.setattr(backend, "_hive_policy", policy)
    args = {"subgoal": "Lift the block", "max_controls": 1}
    lease = {"expires_monotonic": monotonic() + 10}

    def run():
        return backend.execute_bounded("vla_act", args, max_controls=5, envelope={}, lease=lease)

    assert backend.execute("vla_act", args, max_controls=5)["reason"] == "unsupported_envelope"
    denied = run()
    assert denied["reason"] == "envelope_abort" and denied["controls"] == 0
    assert commands == []

    policy.result = {"actions": [[0, 0, 0, 0, 0, 0, -1]] * 4}
    assert run()["controls"] == len(commands) == 1

    policy.result = {"actions": [[0.2, 0, 0, 0, 0, 0, -1]]}
    lease["workspace"] = {"frame": "world", "lower_m": [-0.01, -0.01, 0.09], "upper_m": [0.005, 0.01, 0.11]}
    receipt = run()
    assert receipt["evidence"] == {"envelope_violation": "workspace_limit"}
    assert receipt["controls"] == 0

    robot.control_freq = 10
    request_count = len(policy.requests)
    assert run()["reason"] == "unsupported_envelope"
    assert len(policy.requests) == request_count
    assert len(commands) == 1


def test_raw_horizon_is_capped_and_identifiers_survive_reobservation():
    sample = {**observation(), "request_id": "request", "skill_call_id": "skill", "observation_id": "obs"}
    policy = Policy({"actions": [[0.0] * 7] * 10, "execute_horizon": 5})
    with pytest.raises(ValueError):
        HivePiActuator(policy, params(), max_chunk_controls=6)
    actuator = HivePiActuator(policy, params(), clock=lambda: 10)
    outcome = act(actuator, NativeProbe(), max_controls=10, sample=sample)
    assert outcome["controls"] == 5
    assert outcome["evidence"] == {
        "prediction_controls": 10,
        "inference_s": 0,
        "executed_controls": 5,
        "discarded_controls": 5,
    }
    policy.result["execute_horizon"] = 2
    outcome = act(actuator, NativeProbe(), sample={**sample, "control_step": 5, "observation_id": "new"})
    assert outcome["controls"] == 2
    assert len(policy.requests) == 2
    assert policy.requests[-1][0]["observation_id"] == "new"
    for key in ("skill_call_id", "request_id", "episode_id"):
        assert policy.requests[-1][0][key] == sample[key]


@pytest.mark.policy_wire
def test_diagnostic_identity_is_mandatory_and_mismatch_never_sends_observations():
    msgpack_numpy = pytest.importorskip("openpi_client.msgpack_numpy")
    pytest.importorskip("websockets", minversion="15")
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    metadata = {
        "checkpoint_sha256": "c" * 64,
        "schema": "hive.learned/v1",
        "output_mode": "raw_chunk",
        "action_contract": "libero.normalized_delta7/v1",
        "control_hz": 20,
        "predict_horizon": 10,
        "execute_horizon": 5,
        "diagnostic": True,
    }
    requests = []

    def respond(connection):
        connection.send(msgpack_numpy.packb(metadata))
        try:
            requests.append(msgpack_numpy.unpackb(connection.recv(timeout=2)))
        except ConnectionClosed:
            return
        connection.send(msgpack_numpy.packb({"actions": np.zeros((10, 7), np.float32)}))

    with serve(respond, "127.0.0.1", 0, compression=None) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
            for expected in ({}, {**metadata, "checkpoint_sha256": "d" * 64}):
                with pytest.raises(ValueError):
                    LocalWebsocketPolicy(endpoint, expected_metadata=expected).infer(observation(), timeout_s=2)
            assert requests == []
            policy = LocalWebsocketPolicy(endpoint, expected_metadata=metadata)
            result = policy.infer(observation(), timeout_s=2)
            assert result["execute_horizon"] == 5
            assert len(requests) == 1
        finally:
            server.shutdown()
            thread.join(timeout=2)
