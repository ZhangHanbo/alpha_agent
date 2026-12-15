"""Keep the recording lifecycle correct through Rigo's public entry points."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from multiprocessing.connection import Connection
import socket
from threading import Event, Lock, Thread
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.runtime import worker as runtime
from alpha_agent.rigo import cli
from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.app.campaign import run_campaign
from alpha_agent.rigo.experiments.household.report import _episode
from alpha_agent.rigo.recording import WorkerRecorder, read_events, validate_bundle
from alpha_agent.rigo.runtime.session import EpisodeSession
from tests.fakes import FakeBackend


CASE = {"id": "sample", "split": "development"}
ACTION = {"tool": "ee_move", "args": {"arm": "arm", "position": [0.1, 0.0, 1.0]}}


@pytest.fixture
def fixture_config(monkeypatch, tmp_path):
    @contextmanager
    def open_sim(_name, config, *, recording=None, stderr=None, **_unused):
        sim = FakeBackend(capabilities={"ee_move"})
        recorder = WorkerRecorder(recording) if recording else None
        if recorder:

            def capture(sim_step, sim_time_s, robot, objects, cameras):
                recorder.capture(
                    sim_step=sim_step, sim_time_s=sim_time_s, robot=robot, objects=objects, cameras=cameras
                )

            sim.set_recorder(capture)
        if stderr is not None:
            stderr.write_text("fixture stderr\n")
        try:
            yield sim
        finally:
            if recorder:
                recorder.close()

    monkeypatch.setattr(episodes, "open_registered_worker", open_sim)
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "backend": "libero",
                "cases": [CASE],
                "tools": {"profile": "manipulation"},
                "policy": {"kind": "scripted", "actions": [ACTION]},
                "recording": "turns",
            }
        )
    )
    return path


def test_eval_validate_export_and_resimulate(fixture_config, tmp_path, capsys):
    pytest.importorskip("imageio_ffmpeg")
    run = tmp_path / "run"
    assert cli.main(["eval", "--config", str(fixture_config), "--output", str(run)]) == 0
    assert json.loads((run / "run.json").read_text())["ended"]
    bundle = run / "episodes" / "00000"
    assert cli.main(["validate-bundle", str(bundle)]) == 0
    assert cli.main(["export", str(bundle), "--html"]) == 0
    assert bundle.with_suffix(".html").is_file()
    capsys.readouterr()
    replay = tmp_path / "resimulation"
    assert cli.main(["resimulate", str(bundle), "--record", "full", "--output", str(replay)]) == 0
    assert json.loads(capsys.readouterr().out)["deterministic"]
    assert validate_bundle(replay) == {"valid": True, "complete": True, "errors": []}


@pytest.mark.parametrize("explicit", [True, False])
def test_mcp_finish_ack_or_eof_has_durable_evidence(fixture_config, tmp_path, monkeypatch, explicit):
    pytest.importorskip("mcp")
    from alpha_agent.rigo.interfaces.transports.mcp import stdio

    output = tmp_path / "run"
    episode = output / "episodes" / "00000"

    def serve_stdio(session, *, on_finish, on_close):
        from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge

        bridge = RigoBridge(session, on_finish=on_finish)
        observation = bridge.call("observe", {}).structuredContent["observation"]
        reply = bridge.call(
            "ee_move", {"request_id": "mcp-1", "observation_id": observation["id"], "args": ACTION["args"]}
        )
        assert reply.structuredContent["receipt"]["execution"]["controls"] == 1
        assert not (episode / "result.json").exists()
        if explicit:
            reply = bridge.call("finish", {})
            assert not reply.isError and reply.structuredContent["episode_finished"]
            assert (episode / "result.json").is_file()
        result = bridge._finish("client_eof")
        on_close(bridge.explicit_finish)
        return result

    monkeypatch.setattr(stdio, "serve_stdio", serve_stdio)
    cli.main(["serve-mcp", "--config", str(fixture_config), "--case-id", CASE["id"], "--output", str(output)])
    assert (episode / "result.json").is_file()
    assert validate_bundle(episode) == {"valid": True, "complete": explicit, "errors": []}
    assert read_events(episode)[-1]["kind"] == "session.finished"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["native_success"]["count"] == int(explicit)


@pytest.mark.parametrize("explicit", [True, False])
def test_external_http_finish_ack_or_eof(fixture_config, tmp_path, monkeypatch, capsys, explicit):
    mcp = pytest.importorskip("mcp")
    import httpx
    from mcp.client.streamable_http import streamable_http_client

    from alpha_agent.rigo.drivers import external

    output = tmp_path / "run"
    episode = output / "episodes" / "00000"

    async def use_mcp(url, token):
        async with (
            httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=5, trust_env=False) as http,
            streamable_http_client(url, http_client=http) as (read, write, _),
            mcp.ClientSession(read, write) as client,
        ):
            await client.initialize()
            observed = await client.call_tool("observe", {})
            assert not observed.isError
            assert not (episode / "result.json").exists()
            if explicit:
                reply = await client.call_tool("finish", {})
                assert not reply.isError and reply.structuredContent["episode_finished"]
                assert (episode / "result.json").is_file()

    def run_attached(driver, *, url, token, bundle, model, timeout):
        assert (driver, bundle.directory, model, timeout) == ("codex", episode, "fixture-model", 10)
        assert (output / "evaluation-plan.json").exists()
        assert (output / "protocol.json").exists()
        assert json.loads((output / "run.json").read_text())["ended"] is None
        asyncio.run(use_mcp(url, token))
        return {"status": "completed", "client_version": "fixture-cli"}

    monkeypatch.setattr(external, "run_attached", run_attached)
    args = [
        "external",
        "codex",
        "--config",
        str(fixture_config),
        "--case-id",
        CASE["id"],
        "--output",
        str(output),
        "--model",
        "fixture-model",
        "--timeout",
        "10",
    ]
    assert cli.main(args) == int(not explicit)
    result = json.loads((output / "external-result.json").read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert result["status"] == ("completed" if explicit else "client_eof")
    assert result["native_result"]["score"]["success"] is False
    assert result["native_result"]["reason"] == ("policy_stop" if explicit else "client_eof")
    assert validate_bundle(episode) == {"valid": True, "complete": explicit, "errors": []}
    assert read_events(episode)[-1]["kind"] == "session.finished"
    run = json.loads((output / "run.json").read_text())
    assert run["ended"] and run["client"] == {"driver": "codex", "version": "fixture-cli"}
    summary = json.loads((output / "summary.json").read_text())
    assert summary["native_success"]["count"] == int(explicit)


def test_mcp_and_python_harness_conflict_is_rejected_before_worker_start(tmp_path):
    with pytest.raises(ValueError, match="Python transport"):
        run_campaign({"backend": "libero"}, [CASE], tmp_path / "run", transport="mcp", method=SimpleNamespace())
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("failure", ["program_error", "worker_close", "unscored"])
def test_unusable_native_success_cannot_enter_metrics(monkeypatch, tmp_path, failure):
    @contextmanager
    def worker(*args, **kwargs):
        yield FakeBackend(success_after=0, scores={0: {"scored": failure != "unscored"}})
        if failure == "worker_close":
            raise RuntimeError("could not finalize the worker")

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    output = tmp_path / "run"
    method = SimpleNamespace(
        kind="fixture",
        identity={"kind": "fixture"},
        drive=lambda episode: {"error": "program failed" if failure == "program_error" else None},
    )
    config = {"backend": "robocasa", "recording": "turns"}
    summary, status = run_campaign(config, [CASE], output, method=method)
    assert status == int(failure != "unscored")
    assert len(summary["method_cases"]) == 1
    assert summary["native_success"] == {"count": 0, "rate": None}
    bundle = output / "episodes/00000"
    assert json.loads((bundle / "result.json").read_text())["score"]["success"]
    assert _episode(output, 0, CASE)["status"] == ("unscored" if failure == "unscored" else "invalid_or_incomplete")


def test_stop_interrupts_worker_rpc_before_next_control_tick(monkeypatch, tmp_path):
    sim = FakeBackend(capabilities={"ee_move"}, outcomes=[{"controls": 4}])
    active, resume = Event(), Event()

    def block_at_first_tick(step):
        if step == 1:
            active.set()
            assert resume.wait(timeout=3)

    sim.on_tick = block_at_first_tick
    monkeypatch.setattr(runtime, "_load", lambda *_args: sim)
    host, child = socket.socketpair()
    telemetry, worker_telemetry = socket.socketpair(type=socket.SOCK_DGRAM)
    serving = Thread(target=runtime._serve, args=(child.detach(), "libero", worker_telemetry.detach()), daemon=True)
    serving.start()
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.connection = Connection(host.detach())
    worker.telemetry = telemetry
    worker._progress_lock = Lock()
    worker._progress_request = None
    worker.process = SimpleNamespace(poll=lambda: None)
    worker.timeout, worker.failed = 5, False
    try:
        worker.rpc("build", {})
        worker.rpc("record", {"directory": str(tmp_path), "level": "off", "fps": 10}, False)
        session = EpisodeSession(worker, CASE, max_controls=4, max_controls_per_call=4)
        with ThreadPoolExecutor() as thread:
            pending = thread.submit(
                session.dispatch,
                {"request_id": "active", "observation_id": session.observation["id"], **ACTION},
            )
            try:
                assert active.wait(timeout=3)
                assert worker.request_stop()
            finally:
                resume.set()
            receipt = pending.result(timeout=4)
            assert receipt["status"] == "aborted" and receipt["reason"] == "operator_stop"
            assert receipt["state"] == "halted" and receipt["execution"]["controls"] == 1
            assert session.finish()["status"] == "completed"
            assert sim.controls == 1
    finally:
        worker.connection.send(("close", (), {}))
        worker.connection.close()
        telemetry.close()
        serving.join(timeout=4)
    assert not serving.is_alive()
