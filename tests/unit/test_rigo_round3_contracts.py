from multiprocessing.connection import Connection
from itertools import product
from pathlib import Path
import socket
import sys
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from alpha_agent.rigo.app.config import load_config
from alpha_agent.rigo.app.registry import open_registered_worker
from alpha_agent.rigo.backends.alphagym.t08 import T08
from alpha_agent.rigo.contracts.events import javascript_source
from alpha_agent.rigo.core.errors import ConfigError, RemoteError, WorkerExited, WorkerTimeout
from alpha_agent.rigo.core.jsonio import write_new_json
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.worker import Worker
from alpha_agent.rigo.runtime.tools.definitions import REGISTRY, ToolDefinition
from tests.fakes import FakeBackend, make_case


def test_remote_worker_exception_keeps_type_and_traceback(tmp_path):
    checkpoint = tmp_path / "missing.safetensors"
    config = {"runtime_python": sys.executable, "source_root": str(tmp_path), "checkpoint": str(checkpoint)}
    with pytest.raises(RemoteError) as error, open_registered_worker("perception", config):
        pytest.fail("Worker unexpectedly started")
    assert error.value.method == "build"
    assert error.value.remote_type == "FileNotFoundError"
    assert str(checkpoint) in error.value.remote_message
    assert "Traceback" in error.value.remote_traceback


@pytest.mark.parametrize("exits", [False, True])
def test_worker_loss_and_timeout_have_distinct_errors(exits):
    host, child = socket.socketpair()
    worker = Worker.__new__(Worker)
    worker.process = Mock()
    worker.failed = False
    worker.timeout = 0.02
    with child, Connection(host.detach()) as connection:
        worker.connection = connection
        if exits:
            child.close()
        error = WorkerExited if exits else WorkerTimeout
        with pytest.raises(error, match="observe"):
            worker.rpc("observe")
        assert worker.failed
        assert worker.process.terminate.call_count == (0 if exits else 1)
        with pytest.raises(WorkerExited):
            worker.rpc("observe")


def test_local_worker_path_precedence_and_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RIGO_LOCAL_CONFIG", raising=False)
    task = tmp_path / "task" / "config.json"
    task.parent.mkdir()
    write_new_json(task, {"backend": "libero", "simulator": {"runtime_python": "${worker}", "source_root": "src"}})
    local = tmp_path / "rigo.local.json"
    write_new_json(local, {"worker": "cwd-python"})
    assert load_config(task).simulator.runtime_python == tmp_path / "cwd-python"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    environ = inputs / "env.json"
    explicit = inputs / "explicit.json"
    write_new_json(environ, {"worker": "env-python"})
    write_new_json(explicit, {"worker": "explicit-python"})
    monkeypatch.setenv("RIGO_LOCAL_CONFIG", str(environ))
    assert load_config(task).simulator.runtime_python == inputs / "env-python"
    config = load_config(task, local=explicit)
    assert config.simulator.runtime_python == inputs / "explicit-python"
    assert config.simulator.source_root == task.parent / "src"
    assert "config_version" not in config.to_dict()


def test_invalid_nested_config_reports_a_config_error(tmp_path):
    path = tmp_path / "config.json"
    write_new_json(path, {"backend": "libero", "tools": {"providers": ["sam3"]}})
    with pytest.raises(ConfigError, match="providers"):
        load_config(path)


def test_browser_event_constants_match_the_wire_contract():
    root = Path(__file__).resolve().parents[2]
    source = root / "alpha_agent/rigo/interfaces/console/static/js/events.js"
    assert source.read_text(encoding="utf-8") == javascript_source()


@pytest.mark.parametrize("name", ["grasp", "place", "open", "close"])
def test_t08_tool_schema_only_admits_base_arguments(name):
    override = T08.tool_overrides[name]["parameters"]
    effective = Draft202012Validator(override)
    base = Draft202012Validator(REGISTRY[name].parameters)
    properties = override["properties"]
    candidates = [constraints.get("enum", [constraints.get("const")]) for constraints in properties.values()]
    admitted = [
        arguments
        for values in product(*candidates)
        if effective.is_valid(arguments := dict(zip(properties, values, strict=True)))
    ]
    assert admitted and all(base.is_valid(arguments) for arguments in admitted)


def test_one_tool_definition_supplies_schema_and_host_execution(monkeypatch):
    name = "test_label"
    schema = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
        "additionalProperties": False,
    }
    definition = ToolDefinition(name, "Read a fixture label.", schema, "observation", host=lambda _, args: args)
    monkeypatch.setitem(REGISTRY, name, definition)
    session = EpisodeSession(FakeBackend(), make_case())
    assert next(tool for tool in session.context()["tools"] if tool["name"] == name)["parameters"] == schema

    def dispatch(request, label):
        return session.dispatch(
            {
                "request_id": request,
                "observation_id": session.observation["id"],
                "tool": name,
                "args": {"label": label},
            }
        )

    assert dispatch("invalid", 14)["status"] == "rejected"
    accepted = dispatch("valid", "fixture")
    assert accepted["status"] == "ok"
    assert accepted["execution"]["evidence"] == {"label": "fixture"}
    assert accepted["execution"]["controls"] == 0
