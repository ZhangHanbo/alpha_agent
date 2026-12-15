"""One Episode can address several HIVE Trials, including pre-Trial servers."""

from threading import Thread

import numpy as np
import pytest

from alpha_agent_sdk import ContractError, PolicyError, policies
from alpha_agent.rigo.runtime.tools.providers.hive_pi import wire_request


def observation():
    image = np.zeros((256, 256, 3), np.uint8)
    return {"image": image, "wrist_image": image, "state": np.zeros(8, np.float32), "prompt": "inspect"}


def test_legacy_skill_ids_are_bounded_and_unambiguous():
    request = {"episode_id": "one", "skill_call_id": "a:b", "trial_id": "first"}
    legacy = wire_request(request, {})
    assert legacy["episode_id"] == "one" and "trial_id" not in legacy
    assert "first" in legacy["skill_call_id"]
    other = wire_request({**request, "trial_id": "first:a", "skill_call_id": "b"}, {})
    assert other["skill_call_id"] != legacy["skill_call_id"]
    long = {**request, "trial_id": "a" * 256, "skill_call_id": "z" * 256}
    assert len(wire_request(long, {})["skill_call_id"]) <= 256
    assert wire_request(request, {"supports_trial_id": True}) == request
    assert wire_request(legacy, {}) == legacy
    with pytest.raises(ValueError):
        wire_request({**request, "trial_id": ""}, {})


@pytest.mark.policy_wire
@pytest.mark.parametrize("modern", [True, False])
def test_infer_and_cancel_share_the_negotiated_trial_key(modern):
    pytest.importorskip("hive.data.spec")
    codec = pytest.importorskip("openpi_client.msgpack_numpy")
    serve = pytest.importorskip("websockets.sync.server").serve
    pin = {
        "schema": "hive.learned/v1",
        "output_mode": "raw_chunk",
        "availability": "available",
        "policy_id": "diagnostic.trials",
        "revision": "test",
        "preprocess": "identity",
        "diagnostic": True,
        "action_contract": "libero.normalized_delta7/v1",
        "checkpoint_sha256": "a" * 64,
        "output": "ActionChunk",
        "control_hz": 20,
        "predict_horizon": 10,
        "execute_horizon": 5,
        "replan_horizon": 5,
    }
    requests = []

    def handler(socket):
        metadata = {**pin, "supports_trial_id": True} if modern else pin
        socket.send(codec.packb(metadata))
        data = codec.unpackb(socket.recv(timeout=3))
        requests.append(data)
        response = {"status": "closed"} if "op" in data else {"actions": np.zeros((10, 7), np.float32)}
        socket.send(codec.packb(response))

    with serve(handler, "127.0.0.1", 0, compression=None) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
            with policies.connect(endpoint=endpoint, metadata=pin) as client:
                client.open("fixed", "same", trial_id="A")
                client.infer(observation(), trial_id="A", control_step=0)
                client.open("fixed", "same", trial_id="A")
                client.infer(observation(), control_step=1)
                with pytest.raises(PolicyError):
                    client.open("fixed", "same", trial_id="B")
                client.cancel()
                client.open("fixed", "same", trial_id="B")
                with pytest.raises(ContractError, match="trial_id"):
                    client.infer({**observation(), "trial_id": "A"}, control_step=0)
                client.infer(observation(), control_step=0)
        finally:
            server.shutdown()
            thread.join(timeout=2)

    assert [r.get("op", "infer") for r in requests] == ["infer", "infer", "cancel", "infer", "close"]
    assert {r["episode_id"] for r in requests} == {"fixed"}
    assert requests[0]["request_id"] != requests[3]["request_id"]
    if modern:
        assert [r["trial_id"] for r in requests] == ["A", "A", "A", "B", "B"]
        assert {r["skill_call_id"] for r in requests} == {"same"}
    else:
        assert all("trial_id" not in r for r in requests)
        a, b = requests[0]["skill_call_id"], requests[3]["skill_call_id"]
        assert a != b and [r["skill_call_id"] for r in requests] == [a, a, a, b, b]


@pytest.mark.policy_wire
def test_replay_rejects_an_observation_from_an_old_trial():
    pytest.importorskip("hive.learned_adapters")
    policy = policies.replay("umi_field", {"target_p": [0] * 3, "target_quat": [0, 0, 0, 1]})
    data = {
        "rgb": np.zeros((224, 224, 3), np.uint8),
        "tcp_p": [0] * 3,
        "tcp_quat": [0, 0, 0, 1],
        "obj_pose": [0] * 3,
        "goal": [0] * 3,
    }
    for trial in ("A", "B"):
        policy.open("fixed", "same", trial_id=trial)
        if trial == "B":
            with pytest.raises(ContractError, match="trial_id"):
                policy.infer(data, trial_id="A", control_step=0)
        assert policy.infer(data, control_step=0).frame == "world"
        policy.close()
