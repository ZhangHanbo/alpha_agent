"""Exercise the application and console against a loopback inference service."""

import asyncio
from contextlib import contextmanager
import json
import socket
from threading import Event, Thread
from time import monotonic, sleep

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
import uvicorn

from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.app.remote_models import ModelProfiles, ModelUnavailable
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.interfaces.console.live import LiveSession
from alpha_agent.rigo.contracts.model_service import MODEL_SERVICE_VERSION, ModelStepRequest
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.recording import read_events, read_trace, validate_bundle
from tests.fakes import FakeBackend, make_case


MODEL_ID = "tiny-base"
DIGEST = "a" * 64
TOKEN = "fixture-model-token-987654321"
IDENTITY = {"fingerprint": DIGEST, "base_sha256": "b" * 64, "policy_interface": "fixture", "runtime": {}}
LIMITS = {"image_history": 2, "camera_limit": 1, "receipt_history": 3}
PROPOSAL = {"tool": "ee_move", "args": {"arm": "arm", "position": [0.1, 0.0, 1.0]}}


def _wait_for(predicate, timeout=5.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.01)
    pytest.fail("Timed out waiting for fixture state")


class ModelFixture:
    def __init__(self):
        self.requests = []
        self.seeds = []
        self.closed = []
        self.active = Event()
        self.release = Event()
        self.release.set()
        self.busy = False
        self.disconnect = False

    def _reply(self, **value):
        return JSONResponse({"version": MODEL_SERVICE_VERSION, **value})

    async def health(self, request):
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        return self._reply(
            busy=self.busy,
            models=[
                {
                    "model_id": MODEL_ID,
                    "label": "Fixture",
                    "ready": True,
                    "identity": IDENTITY,
                    "prompt_limits": LIMITS,
                }
            ],
        )

    async def open(self, request):
        data = await request.json()
        self.seeds.append(data["seed"])
        assert data["fingerprint"] == DIGEST
        return self._reply(
            session_id="bound-session",
            episode_id=data["episode_id"],
            model_id=MODEL_ID,
            identity=IDENTITY,
            prompt_limits=LIMITS,
        )

    async def step(self, request):
        data = ModelStepRequest.model_validate(await request.json())
        self.requests.append(data)
        self.active.set()
        if self.disconnect:
            return Response(b"", headers={"Content-Length": "256"})
        await asyncio.to_thread(self.release.wait, 3)
        return self._reply(
            episode_id=data.episode_id,
            request_id=data.request_id,
            observation_id=data.observation_id,
            ordinal=data.ordinal,
            fingerprint=DIGEST,
            decision="propose" if data.ordinal == 0 else "finish",
            proposal=PROPOSAL if data.ordinal == 0 else None,
            response="Fixture proposal" if data.ordinal == 0 else "Done",
        )

    async def close(self, request):
        self.closed.append(request.path_params["session"])
        return Response(status_code=204)


@pytest.fixture
def model_server(tmp_path, monkeypatch):
    fixture = ModelFixture()
    api = Starlette(
        routes=[
            Route("/healthz", fixture.health),
            Route("/v1/sessions", fixture.open, methods=["POST"]),
            Route("/v1/sessions/{session}/step", fixture.step, methods=["POST"]),
            Route("/v1/sessions/{session}", fixture.close, methods=["DELETE"]),
        ]
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(api, lifespan="off", ws="none", log_level="critical"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            _wait_for(lambda: server.started)
            settings = {
                "model_servers": {"lab": {"transport": "forward", "forwarded_port": port, "request_timeout_s": 0.8}},
                "model_profiles": {
                    MODEL_ID: {
                        "method": "remote_model",
                        "label": "Fixture Base",
                        "stage": "base",
                        "server": "lab",
                        "model_id": MODEL_ID,
                        "expected_model_sha256": DIGEST,
                    }
                },
            }
            local = tmp_path / "local.json"
            write_new_json(local, settings)
            monkeypatch.setenv("RIGO_MODEL_TOKEN", TOKEN)
            yield fixture, local
        finally:
            fixture.release.set()
            server.should_exit = True
            thread.join(5)
            assert not thread.is_alive()


@pytest.fixture
def simulated(monkeypatch):
    backend = FakeBackend(capabilities={"ee_move"})

    @contextmanager
    def open_sim(*_args, **_options):
        yield backend

    monkeypatch.setattr(episodes, "open_registered_worker", open_sim)
    return backend


def _config():
    return {
        "backend": "libero",
        "cases": [make_case("fixture", suite="libero")],
        "recording": "turns",
        "policy": {"kind": "remote_model", "profile": MODEL_ID},
    }


def test_remote_eval_records_verified_identity_and_portable_evidence(tmp_path, model_server, simulated):
    fixture, local = model_server
    config, output = tmp_path / "task.json", tmp_path / "remote"
    write_new_json(config, _config())
    assert main(["--local", str(local), "eval", "--config", str(config), "--output", str(output)]) == 0
    bundle = output / "episodes" / "00000"
    assert validate_bundle(bundle) == {"valid": True, "complete": True, "errors": []}
    assert len(simulated.commands) == 1
    trace = read_trace(bundle)
    assert trace[0]["receipt"]["status"] == "ok" and trace[0]["receipt"]["execution"]["controls"] == 1
    assert trace[0]["call"]["request_id"] == "remote-0"
    assert "sample" not in trace[0]
    assert fixture.requests[0].observation.cameras[0].png_b64
    assert [turn.request_id for turn in fixture.requests] == ["remote-0", "remote-1"]
    assert fixture.seeds == [_config()["cases"][0]["seed"]] and fixture.closed == ["bound-session"]
    identity = read_json(output / "evaluation-plan.json")["policy"]
    assert identity["fingerprint"] == DIGEST
    assert read_json(bundle / "manifest.json")["provenance"]["remote_model"] == identity
    rows = [json.loads(line) for line in (bundle / "agent" / "remote.jsonl").read_text().splitlines()]
    assert [row["request_id"] for row in rows] == ["remote-0", "remote-1"]
    assert TOKEN not in json.dumps([identity, rows, read_json(output / "run.json")])


@pytest.mark.parametrize("command", ["stop", "takeover", "timeout", "disconnect"])
def test_delayed_remote_reply_cannot_dispatch_after_control_changes(tmp_path, model_server, simulated, command):
    fixture, local = model_server
    fixture.release.clear()
    fixture.disconnect = command == "disconnect"
    directory = tmp_path / "run" / "episodes" / "00000"
    config = _config()
    with ModelProfiles(local) as profiles:
        live = LiveSession(
            config, config["cases"][0], directory, driver="remote_model", step_mode=False, models=profiles
        )
        live.start()
        assert fixture.active.wait(timeout=6)
        if command in {"stop", "takeover"}:
            live.command({"kind": command})
        if command == "takeover":
            _wait_for(lambda: live.driver == "manual")
            live.command({"kind": "finish"})
        _wait_for(lambda: live.snapshot()["status"] in {"finished", "failed"})
        live.join(5)
        fixture.release.set()
    assert simulated.commands == []
    assert fixture.closed == ["bound-session"]
    result = read_json(directory / "result.json")
    assert result["controls"] == 0
    failure = command in {"timeout", "disconnect"}
    assert validate_bundle(directory) == {"valid": True, "complete": not failure, "errors": []}
    assert (result["status"] == "infrastructure_error") == failure
    assert not any(event["kind"] == "call.received" for event in read_events(directory))


def test_model_profiles_report_identity_mismatch_and_busy(model_server):
    fixture, local = model_server
    fixture.busy = True
    with ModelProfiles(local) as profiles:
        with pytest.raises(ModelUnavailable, match="active episode"):
            profiles.prepare(MODEL_ID)
        assert profiles.describe(MODEL_ID)["status"] == "busy"
    data = read_json(local)
    data["model_profiles"][MODEL_ID]["expected_model_sha256"] = "0" * 64
    altered = local.with_name("different.json")
    write_new_json(altered, data)
    with ModelProfiles(altered) as profiles:
        assert profiles.check(MODEL_ID)["status"] == "identity_mismatch"


def test_single_step_permit_covers_inference_and_verified_dispatch(tmp_path, model_server, simulated):
    fixture, local = model_server
    directory = tmp_path / "run" / "episodes" / "00000"
    config = _config()
    with ModelProfiles(local) as profiles:
        live = LiveSession(
            config, config["cases"][0], directory, driver="remote_model", step_mode=False, models=profiles
        )
        live.command({"kind": "pause"})
        live.start()
        try:
            _wait_for(lambda: (live.snapshot().get("model") or {}).get("status") == "ready")
            assert not fixture.requests
            live.command({"kind": "step"})
            _wait_for(lambda: (live.snapshot()["context"].get("last_receipt") or {}).get("status") == "ok")
            assert len(simulated.commands) == len(fixture.requests) == 1
            assert live.snapshot()["paused"]
        finally:
            if live.snapshot()["status"] not in {"finished", "failed"}:
                live.command({"kind": "stop"})
            live.join(5)
    assert validate_bundle(directory)["complete"]
