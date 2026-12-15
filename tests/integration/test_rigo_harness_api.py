"""Exercise API harnesses through the public Rigo campaign command."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json

import httpx
import numpy as np
import pytest

from alpha_agent.integrations.harnesses import _method
from alpha_agent.rigo.app import episodes, harnesses, teacher, training
from alpha_agent.rigo.app.session import open_session
from alpha_agent.rigo.drivers.chat import ChatClient, ChatProfile
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.runtime.tools.bindings import ToolBindings
from alpha_agent.rigo.runtime.tools.providers import register_segmentation
from tests.fakes import FakeBackend, make_case


@dataclass
class ProgramResult:
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


def completion(text="OK", *, calls=None, finish=None, model="fixture-model"):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    reason = finish or ("tool_calls" if calls else "stop")
    return {"choices": [{"message": message, "finish_reason": reason}], "model": model, "usage": {"total_tokens": 4}}


def function(name, arguments):
    return {"id": "call", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_model_preflights_images_and_structured_calls_without_recording_credentials(monkeypatch):
    monkeypatch.setenv("RIGO_TEST_CREDENTIAL", "test-value")

    def request(req):
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer test-value"
        body = json.loads(req.content)
        assert body["messages"][0]["content"][1]["type"] == "image_url"
        assert body["tool_choice"] == "required"
        assert body["stream"] is False
        return httpx.Response(200, json=completion(None, calls=[function("acknowledge", {"color": "blue"})]))

    model = ChatClient(
        ChatProfile("https://fixture.test/v1", "fixture-model", "RIGO_TEST_CREDENTIAL", images=True, tool_calls=True),
        transport=httpx.MockTransport(request),
    )
    model.preflight()
    assert model.identity["returned_model"] == "fixture-model"
    assert "test-value" not in json.dumps(model.identity)
    assert model.audit[0]["usage"]["total_tokens"] == 4


def test_model_cancels_an_outstanding_request_and_restores_its_generation_profile():
    from asyncio import Event

    started = []

    async def request(req):
        assert json.loads(req.content)["max_completion_tokens"] == 2048
        started.append(True)
        await Event().wait()

    client = ChatClient(
        ChatProfile("https://fixture.test/v1", "fixture-model", token_parameter="max_completion_tokens"),
        transport=httpx.MockTransport(request),
    )
    with client.cancel_when(lambda: bool(started)), pytest.raises(RuntimeError, match="cancelled"):
        client.complete([{"role": "user", "content": "test"}])
    assert client.cancelled is None
    assert client.audit == []


def test_vision_preflight_checks_the_image_is_used():
    client = ChatClient(
        ChatProfile("https://fixture.test/v1", "fixture-model", images=True),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=completion())),
    )
    with pytest.raises(ValueError, match="image preflight"):
        client.preflight()


def test_segmentation_provider_swap_pixel_alias_and_stale_reference():
    @contextmanager
    def provider(config):
        assert config == {"revision": "fixture-v1"}
        yield lambda rgb, _: [{"mask": np.ones(rgb.shape[:2], dtype=bool), "score": 1, "box": [0, 0, 4, 3]}]

    register_segmentation("harness_fixture", provider)
    config = {
        "backend": "alphagym",
        "tools": {
            "profile": "matched-arm",
            "include": ["segment", "project_target", "ee_move"],
            "providers": {"sam3": {"kind": "harness_fixture", "revision": "fixture-v1"}},
        },
    }
    with ExitStack() as stack:
        session = open_session(stack, FakeBackend(), config, make_case())
        bindings = ToolBindings(session.specs, {"pixel": {"tool": "project_target", "wrapper": "pixel_xy"}})
        port = harnesses.EpisodePort(session, bindings)
        previous = port.observe()["observation"]["id"]
        assert port.call("segment", {"camera": "main", "prompt": "block"})["receipt"]["claims"][0]["kind"] == "mask"
        assert (
            port.call("pixel", {"camera": "main", "x": 1, "y": 1})["receipt"]["claims"][0]["kind"] == "grounded_target"
        )
        assert port.call("ee_move", {"arm": "arm", "position": [0.1, 0, 1]})["receipt"]["status"] == "ok"
        stale = port.call("pixel", {"camera": "main", "x": 1, "y": 1}, observation_id=previous)["receipt"]
        assert stale["status"] == "rejected" and stale["execution"]["controls"] == 0
        with pytest.raises(ValueError, match="Incompatible wrapper"):
            ToolBindings(session.specs, {"invalid": {"tool": "ee_move", "wrapper": "pixel_xy"}})


@pytest.mark.parametrize("finish", ["length", "content_filter", None])
def test_model_rejects_incomplete_responses(finish):
    response = completion("partial", finish=finish)
    if finish is None:
        del response["choices"][0]["finish_reason"]
    client = ChatClient(
        ChatProfile("http://127.0.0.1:8000", "fixture-model"),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response)),
    )
    with pytest.raises(ValueError, match="complete|invalid"):
        client.complete([{"role": "user", "content": "test"}])


@pytest.mark.parametrize("kind", ["cap", "capx", "aspire", "rax"])
def test_harnesses_share_cli_campaign_and_score(kind, monkeypatch, tmp_path):
    def model_request(request):
        data = json.loads(request.content)
        if data.get("tool_choice") == "required":
            result = completion(None, calls=[function("acknowledge", {"color": "blue"})])
        elif data.get("tools"):
            result = completion(None, calls=[function("ee_move", {"arm": "arm", "position": [0.1, 0, 1]})])
        elif len(data["messages"]) == 1:
            result = completion()
        else:
            source = "def main(ctx):\n    pass" if kind == "rax" else "pass"
            result = completion(source)
        return httpx.Response(200, json=result)

    def trusted_program(port, _tools, _source, **_options):
        result = port.call("ee_move", {"arm": "arm", "position": [0.1, 0, 1]})
        assert result["receipt"]["status"] == "ok"
        return ProgramResult()

    @contextmanager
    def open_sim(*_args, **_kwargs):
        yield FakeBackend(success_after=1)

    monkeypatch.setattr(episodes, "open_registered_worker", open_sim)
    monkeypatch.setattr(harnesses, "open_backend", open_sim)
    monkeypatch.setattr(_method, "run_program", trusted_program)
    monkeypatch.setattr(
        harnesses, "ChatClient", lambda profile: ChatClient(profile, transport=httpx.MockTransport(model_request))
    )
    local = tmp_path / "local.json"
    local.write_text(
        json.dumps(
            {
                "api_models": {
                    "fixture": {
                        "base_url": "https://fixture.test/v1",
                        "model": "fixture-model",
                        "images": True,
                        "tool_calls": True,
                    }
                }
            }
        )
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "backend": "alphagym",
                "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
                "recording": "turns",
                "harness": {"kind": kind},
                "model": {"profile": "fixture"},
                "tools": {"profile": "matched-arm"},
                "cases": [
                    {"id": "author", "seed": 1, "split": "development", "task_id": "transfer"},
                    {"id": "check", "seed": 2, "split": "development", "task_id": "transfer"},
                    {"id": "held", "seed": 3, "split": "final", "task_id": "transfer"},
                ],
            }
        )
    )
    output = tmp_path / "output"
    assert (
        main(["--local", str(local), "eval", "--config", str(config), "--split", "final", "--output", str(output)]) == 0
    )
    method = json.loads((output / "episodes/00000/method.json").read_text())
    score = json.loads((output / "episodes/00000/evaluator-annex.json").read_text())["native_score"]
    assert score["success"] is True
    assert method["complete"] and method["executed_requests"] == [{"tool": "ee_move", "request_id": "harness-00000"}]
    assert (output / "evaluation-plan.json").exists()
    if kind in {"aspire", "rax"}:
        assert (tmp_path / "output.development/harness-artifact.json").is_file()


def test_api_teacher_admits_one_verified_trace_and_rebuilds_same_digest(monkeypatch, tmp_path):
    @contextmanager
    def open_sim(*_args, **_kwargs):
        yield FakeBackend(success_after=1)

    def trusted_program(port, _tools, _source, **_options):
        assert port.call("ee_move", {"arm": "arm", "position": [0.1, 0, 1]})["receipt"]["status"] == "ok"
        return ProgramResult()

    monkeypatch.setattr(episodes, "open_registered_worker", open_sim)
    monkeypatch.setattr(teacher, "open_backend", open_sim)
    monkeypatch.setattr(training, "open_backend", open_sim)
    monkeypatch.setattr(_method, "run_program", trusted_program)
    model = ChatClient(
        ChatProfile("https://fixture.test/v1", "fixture-model"),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=completion("pass"))),
    )
    case = make_case("teacher", split="train", partition="train")
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
        "cases": [case],
        "teacher": {"kind": "api"},
        "harness": {"kind": "cap"},
        "tools": "matched-arm",
    }
    source = tmp_path / "source"
    summary, status = teacher.run_teacher_campaign(config, [case], source, api_model=model)
    assert status == 0 and summary["demonstrations_verified"] == 1
    prepared = training.prepare_data(config, [source], tmp_path / "first")
    repeated = training.prepare_data(config, [source], tmp_path / "second")
    assert prepared["admitted"] == 1 and repeated["dataset_sha256"] == prepared["dataset_sha256"]


def test_rigo_eval_accepts_existing_rpent_spec(monkeypatch, tmp_path):
    from alpha_agent.harness.runner import HarnessWrapper

    spec = tmp_path / "rpent.json"
    spec.write_text(json.dumps({"method": {"kind": "rpent"}, "rigo_config": "rigo.json"}))
    output = tmp_path / "output"

    def run(_self, path, **options):
        assert path == spec and options["output"] == output
        assert options["overrides"] == {"partition": "final", "case_ids": ["case-1"]}
        assert options["recording"] == "turns" and options["qualification"] is True
        return {"complete": True}

    monkeypatch.setattr(HarnessWrapper, "run", run)
    assert (
        main(
            [
                "eval",
                "--config",
                str(spec),
                "--output",
                str(output),
                "--split",
                "final",
                "--case-id",
                "case-1",
                "--record",
                "turns",
                "--qualification",
            ]
        )
        == 0
    )
