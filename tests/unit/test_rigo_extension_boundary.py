"""Exercise the same public driver and configuration contracts as integrations."""

from contextlib import ExitStack
import json

import pytest

from alpha_agent.rigo.app.config import parse_config
from alpha_agent.rigo.app.remote_models import ModelProfiles
from alpha_agent.rigo.app.session import open_session
from alpha_agent.rigo.app.training import train
from alpha_agent.rigo.contracts import AgentDriver, ToolCall
from alpha_agent.rigo.contracts.driver import Driver, DriverStep
from alpha_agent.rigo.core.errors import ConfigError
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.learn import sft
from alpha_agent.rigo.runtime.drive import ActorDriver, ScriptedDriver, run_driver
from alpha_agent.rigo.runtime.session import EpisodeSession
from tests.fakes import FakeBackend, make_case


@pytest.mark.parametrize(
    "bad",
    [
        {"runtime": {"allow_irreversible": "false"}},
        {"runtime": {"simulation": 0}},
        {"runtime": {"max_wall_s": "30"}},
        {"runtime": {"risk_budget": True}},
        {"simulator": {"allow_dirty": "false"}},
        {"step_mode": "no"},
    ],
)
def test_config_rejects_ambiguous_values_before_execution(tmp_path, bad):
    with pytest.raises(ConfigError):
        parse_config({"backend": "alphagym", **bad}, path=tmp_path / "config.json")


def test_execution_config_keeps_wire_numbers_omissions_and_approval(tmp_path):
    raw = {
        "backend": "alphagym",
        "runtime": {"allow_irreversible": False, "max_wall_s": 30},
        "policy": {"kind": "plugin"},
        "extensions": {"fixture": {"label": "plugin-1"}},
    }
    parsed = parse_config(raw, path=tmp_path / "config.json")
    assert parsed.to_dict() == raw
    config = parsed.execution_dict()
    assert json.dumps(config, sort_keys=True) == json.dumps(raw, sort_keys=True)
    with ExitStack() as stack:
        session = open_session(stack, FakeBackend(held="fixture"), config, make_case())
        receipt = session.dispatch(
            ToolCall("release", session.observation["id"], "gripper_set", {"arm": "arm", "width_m": 0.08})
        )
        assert receipt["reason"] == "approval_unavailable" and receipt["execution"]["controls"] == 0


class MinimalDriver:
    def reset(self, seed):
        self.seed = seed

    def act(self, context, history):
        if history:
            return DriverStep(None)
        return DriverStep(
            ToolCall(f"fixture-{self.seed}", context["observation"]["id"], "focus_view", {"camera": "main"})
        )


def test_public_driver_contract_accepts_a_typed_call_and_emits_matching_evidence():
    assert AgentDriver is Driver
    events = []
    session = EpisodeSession(FakeBackend(), make_case(), event_sink=lambda *args, **meta: events.append((args, meta)))
    result = run_driver(session, MinimalDriver(), seed=7)
    (first,) = result["history"]
    assert first["receipt"]["status"] == "ok"
    assert first["call"]["request_id"] == "fixture-7"
    response, meta = next((args[1], meta) for args, meta in events if args[0] == "agent.responded")
    assert meta["request_id"] == "fixture-7"
    assert response["call"] == first["call"]
    json.dumps(response)


@pytest.mark.parametrize(
    "driver",
    [
        MinimalDriver(),
        ActorDriver(lambda *_: {"tool": "focus_view", "args": {"camera": "main"}}),
        ScriptedDriver([{"tool": "focus_view", "args": {"camera": "main"}}]),
    ],
)
def test_before_dispatch_can_cancel_a_local_decision(driver):
    session = EpisodeSession(FakeBackend(), make_case())

    def interrupt():
        raise RuntimeError("manual takeover")

    with pytest.raises(RuntimeError, match="manual takeover"):
        run_driver(session, driver, seed=7, before_dispatch=interrupt)
    assert session.history == []


def test_sft_resolves_the_same_local_model_as_evaluation(tmp_path, monkeypatch):
    local = tmp_path / "settings.json"
    profile = {"method": "model", "label": "Fixture", "model": {"source": "./fixture", "device": "cpu"}}
    local.write_text(json.dumps({"model_profiles": {"fixture": profile}}))
    task = tmp_path / "task.json"
    config = {"backend": "alphagym", "policy": {"kind": "model", "profile": "fixture"}}
    task.write_text(json.dumps(config))
    received = []

    def capture(model, *_args, **_kwargs):
        received.append(model)
        return {"status": "completed"}

    monkeypatch.setattr(sft, "train_sft", capture)
    assert (
        main(
            [
                "--local",
                str(local),
                "train",
                "sft",
                "--config",
                str(task),
                "--output",
                str(tmp_path / "run"),
                "--demonstrations",
                str(tmp_path / "data"),
            ]
        )
        == 0
    )
    with ModelProfiles(local) as profiles:
        assert profiles.local_path == local
        assert received == [profiles.resolved_config(config)["policy"]["model"]]
    assert received[0]["source"] == str((tmp_path / "fixture").resolve())


def test_training_rejects_an_unknown_named_model_before_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "train_sft", lambda *_args, **_kwargs: pytest.fail("unexpected default model"))
    config = {"backend": "alphagym", "policy": {"kind": "model", "profile": "unknown"}}
    with pytest.raises(ConfigError, match="model profile"):
        train(config, "sft", tmp_path / "run", demonstrations=tmp_path / "data")
