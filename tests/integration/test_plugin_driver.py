"""Exercise the plugin channel with trusted repository examples and in-memory simulators."""

import json
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
from types import SimpleNamespace

import httpx
import pytest

from alpha_agent.rigo.app import plugins
from alpha_agent.rigo.app.episodes import HostedEpisode
from alpha_agent.rigo.app.plugins import PluginCatalog, PluginDriver, transport
from alpha_agent.rigo.contracts.model_service import InferenceCancelled
from alpha_agent.rigo.contracts.plugins import MAX_REPLY
from alpha_agent.rigo.core.jsonio import write_new_json
from alpha_agent.rigo.drivers.chat import ChatClient
from alpha_agent.rigo.runtime.drive import run_driver
from alpha_agent.rigo.runtime.session import EpisodeSession
from tests.fakes import FakeBackend, make_case
from tests.unit.test_rigo_plugin_examples import _example_wheel


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def example_worker(tmp_path, monkeypatch):
    # Only the built-in examples run in this clean test interpreter. The production command
    # always requires the isolated Linux worker, including for packages installed locally.
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    script = tmp_path / "worker.py"
    shutil.copyfile(ROOT / "deploy/plugins/worker.py", script)
    shutil.copytree(ROOT / "sdk/alpha_agent_sdk", tmp_path / "alpha_agent_sdk")
    monkeypatch.setattr(transport, "command", lambda _: [sys.executable, "-I", "-S", "-B", "-u", str(script)])
    local = tmp_path / "local.json"
    write_new_json(
        local,
        {
            "plugin_worker": {"directory": "examples", "ssh_host": "test-only"},
            "api_models": {"fixture": {"model": "test-model", "base_url": "https://fixture.test/v1"}},
        },
    )

    def enable(kind):
        package = _example_wheel(tmp_path, kind)
        catalog = PluginCatalog(local)
        catalog.install(package.path)
        catalog.set_enabled({"id": package.spec.id, "digest": package.digest, "enabled": True})
        return local, catalog, package

    return enable


@pytest.mark.parametrize("kind", ["agent", "harness", "model"])
def test_example_drives_a_real_session_and_only_the_host_performs_inference(example_worker, monkeypatch, kind):
    from alpha_agent.rigo.app import inference

    local, catalog, package = example_worker(kind)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"finish_reason": "stop", "message": {"content": "main"}}],
                "usage": {"total_tokens": 12},
            },
        )

    monkeypatch.setattr(
        inference, "ChatClient", lambda profile: ChatClient(profile, transport=httpx.MockTransport(respond))
    )
    profile = "fixture" if kind == "model" else None
    policy = plugins.plugin_policy(catalog, package.spec.id, "alphagym", profile=profile)
    provenance = {}
    backend = FakeBackend()
    episode = HostedEpisode(
        EpisodeSession(backend, make_case()), backend, SimpleNamespace(update_provenance=provenance.update)
    )
    result = plugins.drive_plugin(episode, {"backend": "alphagym", "policy": policy}, local=local)
    assert result["reason"] == "policy_stop"
    (turn,) = result["history"]
    assert turn["call"]["tool"] == "focus_view" and turn["call"]["request_id"] == "plugin-0"
    assert turn["receipt"]["status"] == "ok" and not backend.commands
    assert provenance["extension"]["digest"] == package.digest
    assert len(requests) == int(kind == "model")
    if requests:
        prompt = requests[0]["messages"][0]["content"]
        assert len(prompt) == 1 and "Move the fixture arm" in prompt[0]["text"]
        assert turn["sample"]["inferences"][0]["usage"]["total_tokens"] == 12


@pytest.mark.parametrize("character", ["选", "\x00"], ids=["multibyte", "escaped-controls"])
def test_worker_enforces_the_encoded_size_of_a_full_length_prompt(example_worker, character):
    _, catalog, package = example_worker("model")
    suffix = "\nChoose the best initial view from ['main']. Reply with just one camera name."
    instruction = character * (32768 - len("Task: ") - len(suffix))
    turn = {"ordinal": 0, "observation_id": "obs-1", "turn_token": "a" * 32}
    view = {
        "observation": {"id": "obs-1", "instruction": instruction},
        "embodiment": {"cameras": ["main"]},
    }
    end = monotonic() + 5
    with transport.connect(package, catalog.worker, {}, 0, lambda: None, end) as pipe:
        pipe.send({"op": "act", **turn, "view": view}, end)
        if character == "\x00":
            # Escaped controls need six bytes each. The worker rejects the frame before writing it.
            with pytest.raises(RuntimeError, match="disconnected"):
                pipe.receive(end)
            return
        assert pipe.receive(end) == {"op": "infer", **turn, "prompt": f"Task: {instruction}{suffix}"}
        pipe.send({"op": "inference", **turn, "text": "main"}, end)
        assert pipe.receive(end) == {"op": "step", **turn, "call": {"tool": "focus_view", "args": {"camera": "main"}}}


def test_worker_supervisor_enforces_a_bounded_episode_even_without_more_frames(example_worker):
    _, catalog, package = example_worker("agent")
    end = monotonic() + 5
    with transport.connect(package, catalog.worker, package.spec.options({}), 0, lambda: None, end, wall_s=0.7) as pipe:
        with pytest.raises(RuntimeError, match="disconnected"):
            pipe.receive(end)


def test_cancelled_frame_wait_terminates_the_worker(example_worker):
    _, catalog, package = example_worker("agent")
    cancelled = False

    def check():
        if cancelled:
            raise InferenceCancelled("operator stop")

    with pytest.raises(InferenceCancelled, match="operator stop"):
        with transport.connect(package, catalog.worker, package.spec.options({}), 0, check, monotonic() + 5) as pipe:
            cancelled = True
            pipe.receive(monotonic() + 5)
    assert pipe.source.closed and pipe.sink.closed


class ReplyChannel:
    def __init__(self, reply):
        self.reply = reply

    def send(self, message, _deadline):
        self.view = message["view"]
        self.turn = {field: message[field] for field in ("ordinal", "observation_id", "turn_token")}

    def receive(self, _deadline):
        return {**self.turn, **self.reply}


def _driver(reply, tools=("focus_view",)):
    channel = ReplyChannel(reply)
    package = SimpleNamespace(spec=SimpleNamespace(tools=tools, permissions=["observation", "propose"]))
    return PluginDriver(
        channel, package, SimpleNamespace(max_inferences=1), None, lambda: monotonic() + 5, lambda: None
    )


@pytest.mark.parametrize(
    "field, wrong", [("ordinal", 7), ("ordinal", False), ("turn_token", "old"), ("observation_id", "obs-999")]
)
@pytest.mark.parametrize("op", ["step", "infer"])
def test_stale_turns_are_rejected_before_inference_or_dispatch(field, wrong, op):
    session = EpisodeSession(FakeBackend(), make_case())
    driver = _driver({"op": op, field: wrong})
    with pytest.raises(ValueError, match="pending turn and observation"):
        run_driver(session, driver, seed=1)
    assert not session.history


@pytest.mark.parametrize("tools", [[], ["project_target"]])
def test_only_explicit_tool_and_image_permissions_are_granted(tools):
    session = EpisodeSession(FakeBackend(), make_case())
    driver = _driver({"op": "step", "call": {"tool": "focus_view", "args": {"camera": "main"}}}, tools)
    with pytest.raises(ValueError, match="Tool unavailable"):
        run_driver(session, driver, seed=1)
    assert [tool["name"] for tool in driver.pipe.view["tools"]] == tools
    assert "cameras" not in driver.pipe.view["observation"]
    assert not session.history


def test_plugin_cannot_request_inference_without_permission():
    driver = _driver({"op": "infer", "prompt": "test"})
    with pytest.raises(ValueError, match="inference is unavailable"):
        run_driver(EpisodeSession(FakeBackend(), make_case()), driver, seed=1)


def test_permitted_tool_still_passes_through_the_host_verifier():
    backend = FakeBackend()
    session = EpisodeSession(backend, make_case(), mode="observe", max_calls=1)
    driver = _driver(
        {
            "op": "step",
            "call": {
                "tool": "ee_move",
                "args": {"arm": "arm", "position": [0.1, 0, 1]},
            },
        },
        ["ee_move"],
    )
    result = run_driver(session, driver, seed=1)
    assert result["history"][0]["receipt"]["reason"] == "mode_blocks_effect"
    assert result["controls"] == 0 and not backend.commands


@pytest.mark.parametrize("payload", [b"[]", b"{", b'{"x": NaN}', b'{"op": "step", "op": "infer"}', b"a" * MAX_REPLY])
def test_malformed_and_oversized_frames_fail_closed(payload, tmp_path):
    path = tmp_path / "input"
    path.write_bytes(payload + b"\n")
    with path.open("rb") as source, open(os.devnull, "wb") as sink:
        channel = transport.Channel(SimpleNamespace(stdout=source, stdin=sink), lambda: None)
        with pytest.raises(ValueError):
            channel.receive(monotonic() + 1)


def test_frame_deadline_applies_also_to_queued_data():
    read, write = os.pipe()
    with os.fdopen(read, "rb") as source, os.fdopen(write, "wb") as sink:
        channel = transport.Channel(SimpleNamespace(stdout=source, stdin=sink), lambda: None)
        channel.buffer.extend(b'{"op": "step"}\n')
        with pytest.raises(TimeoutError, match="response deadline"):
            channel.receive(monotonic() - 1)
