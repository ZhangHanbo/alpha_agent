import asyncio
from contextlib import nullcontext
from importlib import metadata
import json
import socket
import sys
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from alpha_agent.rigo.contracts.model_service import (
    MODEL_SERVICE_VERSION,
    InferenceCancelled,
    InferenceError,
    InferenceTimeout,
    ModelIdentity,
    ModelSession,
    ModelStepResponse,
    PromptLimits,
)
from alpha_agent.rigo.drivers.vlm.checkpoint import ModelDescriptor, ServedModel, describe_served_model
from alpha_agent.rigo.drivers.vlm.remote import RemoteDriver, decode_model_input
from alpha_agent.rigo.interfaces.transports.model.client import RemoteModelClient
from alpha_agent.rigo.interfaces.transports.model.server import ModelServerConfig, create_model_app
from alpha_agent.rigo.interfaces.transports.model import tunnel


TOKEN = "local-test-token"
LIMITS = PromptLimits(image_history=2, camera_limit=1, receipt_history=3)


def identity(key):
    return ModelIdentity(fingerprint=key * 64, policy_interface="robot-tool-json-v1", runtime={"torch": "test"})


class FixturePolicy:
    def __init__(self, seeds):
        self.seeds = seeds

    def new_episode(self, seed):
        self.seeds.append(seed)
        return self

    def propose(self, observation, _tools, _history, *, timeout_s):
        assert timeout_s > 0
        assert observation["instruction"] == "Move the block."
        return {"id": "model-provided-id", "tool": "focus_view", "args": {"camera": "front"}}, "model response"


def fixture_app(descriptions, loads, seeds, *, before_load=None):
    def describe(model, _checkpoint, _base_sha):
        descriptions.append(model["name"])
        return ModelDescriptor(identity(model["name"]), LIMITS)

    def load(model, _checkpoint, _base_sha):
        loads.append(model["name"])
        if before_load is not None:
            before_load()
        return ServedModel(FixturePolicy(seeds), identity(model["name"]), LIMITS)

    config = ModelServerConfig(models={name: {"label": name.upper(), "model": {"name": name}} for name in ("a", "b")})
    return create_model_app(config, token=TOKEN, describe=describe, loader=load)


def open_episode(client, *, model="a", seed=7, episode="episode"):
    return client.post(
        "/v1/sessions",
        json={
            "version": MODEL_SERVICE_VERSION,
            "episode_id": episode,
            "model_id": model,
            "fingerprint": model * 64,
            "seed": seed,
        },
    )


def step(client, session_id, *, ordinal=0, episode="episode", request_id="remote-0"):
    return client.post(
        f"/v1/sessions/{session_id}/step",
        json={
            "version": MODEL_SERVICE_VERSION,
            "episode_id": episode,
            "request_id": request_id,
            "observation_id": "obs-0",
            "ordinal": ordinal,
            "observation": {"id": "obs-0", "instruction": "Move the block."},
            "tools": [],
            "history": [],
        },
    )


def service_client(app):
    return TestClient(app, base_url="http://127.0.0.1", headers={"authorization": f"Bearer {TOKEN}"})


def test_service_health_auth_sequence_and_model_reuse():
    descriptions, loads, seeds = [], [], []
    with service_client(fixture_app(descriptions, loads, seeds)) as client:
        assert client.get("/healthz", headers={"authorization": ""}).status_code == 401
        assert client.get("/healthz", headers={"origin": "http://127.0.0.1"}).status_code == 403
        health = client.get("/healthz").json()
        assert health["version"] == MODEL_SERVICE_VERSION and not health["busy"]
        assert descriptions == ["a", "b"] and loads == []
        assert all(item["ready"] for item in health["models"])

        opened = open_episode(client)
        assert opened.status_code == 201
        first = opened.json()["session_id"]
        assert client.get("/healthz").json()["busy"]
        assert open_episode(client, model="b").status_code == 409
        assert step(client, first, episode="different").status_code == 409
        assert step(client, first, ordinal=1).status_code == 409

        reply = step(client, first).json()
        assert reply["decision"] == "propose"
        assert reply["request_id"] == "remote-0" and reply["observation_id"] == "obs-0"
        assert reply["proposal"] == {"tool": "focus_view", "args": {"camera": "front"}}
        assert step(client, first, ordinal=1).status_code == 409
        assert client.delete(f"/v1/sessions/{first}").status_code == 204
        assert step(client, first).status_code == 404

        second = open_episode(client, seed=8).json()["session_id"]
        assert second != first and loads == ["a"] and seeds == [7, 8]
        assert client.delete(f"/v1/sessions/{second}").status_code == 204
        assert open_episode(client, model="b", seed=9).status_code == 201
        assert loads == ["a", "b"] and seeds == [7, 8, 9]


def test_service_reports_busy_during_cold_open():
    entered, released = Event(), Event()
    result = []

    def wait_for_release():
        entered.set()
        assert released.wait(3)

    with service_client(fixture_app([], [], [], before_load=wait_for_release)) as client:
        launch = Thread(target=lambda: result.append(open_episode(client)), daemon=True)
        launch.start()
        try:
            assert entered.wait(3)
            assert client.get("/healthz").json()["busy"]
            assert open_episode(client, model="b").status_code == 409
        finally:
            released.set()
            launch.join(3)
        assert result[0].status_code == 201


def test_named_base_readiness_verifies_all_offline_weight_shards(monkeypatch, tmp_path):
    calls = []

    def cached(*args, **kwargs):
        calls.append((args, kwargs))
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=cached))
    monkeypatch.setattr(metadata, "version", lambda _: "test")
    (tmp_path / "config.json").write_text("{}")
    index = {"weight_map": {"tensor1": "part1.safetensors", "tensor2": "part2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "part1.safetensors").write_bytes(b"staged")
    spec = {"source": "hub/model", "revision": "a" * 40}
    with pytest.raises(ValueError, match="missing its weights or weight shards"):
        describe_served_model(spec)
    (tmp_path / "part2.safetensors").write_bytes(b"staged")
    descriptor = describe_served_model(spec)
    assert descriptor.identity.base_revision == "a" * 40
    assert calls == [(("hub/model",), {"revision": "a" * 40, "local_files_only": True})] * 2


class FixtureClient:
    def __init__(self):
        self.requests = []
        self.closed = []
        self.drift = False

    def open_session(self, request, **_):
        return ModelSession(
            session_id="server-session",
            episode_id=request.episode_id,
            model_id=request.model_id,
            identity=identity("a"),
            prompt_limits=LIMITS,
        )

    def close_session(self, session_id):
        self.closed.append(session_id)

    def step(self, _session_id, request, **_):
        self.requests.append(request)
        return ModelStepResponse(
            episode_id=request.episode_id,
            request_id=request.request_id,
            ordinal=request.ordinal,
            observation_id="wrong" if self.drift else request.observation_id,
            fingerprint="a" * 64,
            decision="propose",
            proposal={"tool": "focus_view", "args": {"camera": "front"}},
            response="raw model text",
        )


def test_driver_preserves_bounded_rgb_and_records_only_portable_response():
    service, records = FixtureClient(), []
    driver = RemoteDriver(
        service,
        "a",
        "a" * 64,
        episode_id="ep",
        deadline=lambda: monotonic() + 5,
        cancelled=lambda: False,
        record=records.append,
    )
    driver.reset(7)
    rgb = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
    observation = {
        "id": "obs-2",
        "instruction": "Move the block.",
        "focus_camera": "front",
        "cameras": {
            "side": {"rgb": rgb},
            "front": {"rgb": rgb, "depth": np.zeros((2, 3), dtype=np.float32)},
        },
        "robot": {"arm": {"pose": [0.0], "ground_truth": "SECRET"}},
        "evaluator_annex": "SECRET",
    }
    older = {**observation, "id": "obs-1"}
    history = [{"observation": older, "receipt": {"status": "ok", "faults": "SECRET"}, "sample": {"inputs": "SECRET"}}]
    result = driver.act_turn({"observation": observation, "tools": []}, history, request_id="remote-0", ordinal=0)
    assert result.call == {"tool": "focus_view", "args": {"camera": "front"}} and result.sample is None
    wire = service.requests[0]
    assert "SECRET" not in wire.model_dump_json() and "depth" not in wire.model_dump_json()
    current, _, prior = decode_model_input(wire, LIMITS)
    assert list(current["cameras"]) == ["front"] and prior[0]["observation"]["id"] == "obs-1"
    np.testing.assert_array_equal(current["cameras"]["front"]["rgb"], rgb)
    assert records[0]["response"] == "raw model text" and "sample" not in records[0]

    service.drift = True
    with pytest.raises(InferenceError, match="pending turn"):
        driver.act_turn({"observation": observation, "tools": []}, [], request_id="remote-1", ordinal=1)
    assert len(records) == 1
    driver.close()
    driver.close()
    assert service.closed == ["server-session"]


@pytest.mark.parametrize("cancel", [False, True])
def test_client_stops_waiting_and_cancels_inflight_exchange(monkeypatch, cancel):
    client = RemoteModelClient("http://127.0.0.1:8764", token=TOKEN, timeout_s=2)
    entered, task_closed = Event(), Event()

    async def blocked(*_):
        entered.set()
        try:
            await asyncio.sleep(4)
        finally:
            task_closed.set()

    monkeypatch.setattr(client, "_exchange", blocked)
    deadline = monotonic() + (2 if cancel else 0.08)
    with pytest.raises(InferenceCancelled if cancel else InferenceTimeout):
        client.health(deadline=deadline, cancelled=lambda: cancel and entered.is_set())
    assert task_closed.is_set()


def test_tunnel_uses_authenticated_loopback_and_closes_child(monkeypatch):
    seen = []

    class Child:
        running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self, *, timeout):
            assert timeout > 0 and not self.running

    child = Child()

    def popen(args, **_):
        seen.extend(args)
        return child

    monkeypatch.setattr(tunnel, "Popen", popen)
    monkeypatch.setattr(tunnel.socket, "create_connection", lambda *_args, **_kwargs: nullcontext())
    with tunnel.open_tunnel("gpu-test", None, 8770) as url:
        assert url.startswith("http://127.0.0.1:") and child.running
    assert "StrictHostKeyChecking=yes" in seen and "BatchMode=yes" in seen
    port = url.rsplit(":", 1)[1]
    assert f"127.0.0.1:{port}:127.0.0.1:8770" in seen and not child.running

    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        with (
            pytest.raises(InferenceError, match="already in use"),
            tunnel.open_tunnel("gpu-test", held.getsockname()[1], 8770),
        ):
            pytest.fail("A busy forwarding port was accepted")
