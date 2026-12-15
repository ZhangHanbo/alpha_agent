"""Exercise each code-policy workflow using deterministic model and episode fixtures."""

from copy import deepcopy
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.integrations.harnesses import _method, aspire, cap, capx, program, rax


TOOLS = SimpleNamespace(
    specs=[
        {
            "name": "move",
            "description": "Move to a position.",
            "parameters": {"type": "object", "properties": {"position": {"type": "number"}}},
        }
    ]
)


class Episode:
    def __init__(self, case=0):
        self.case = case
        self.calls = []
        self.finished = False
        self.finish_calls = 0

    def observe(self):
        return {
            "observation": {
                "id": f"case-{self.case}-step-{len(self.calls)}",
                "instruction": "Move to one.",
                "cameras": {"main": {"rgb": np.zeros((2, 3, 3), dtype=np.uint8)}},
            }
        }

    def call(self, tool, args, **_):
        self.calls.append((tool, args))
        return {"receipt": {"status": "ok"}, **self.observe()}

    def finish(self):
        self.finish_calls += 1
        self.finished = True


class Model:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, *, tools=None):
        self.requests.append((deepcopy(messages), tools))
        reply = next(self.replies)
        return SimpleNamespace(
            text=reply if isinstance(reply, str) else "",
            tool_calls=() if isinstance(reply, str) else tuple(reply),
            usage={},
        )


class Development:
    def __init__(self):
        self.runs = []

    def run(self, callback, *, verify=False):
        case = 99 if verify else len(self.runs)
        episode = Episode(case)
        result = callback(episode)
        self.runs.append((episode, verify, result))
        completed = episode.finished and result["error"] is None
        return {
            "status": "completed" if completed else "incomplete",
            "success": completed and ("move", {"position": 1}) in episode.calls,
        }


@pytest.fixture
def programs(monkeypatch):
    executions = []

    def fake(episode, tools, source, *, entrypoint, timeout):
        assert tools is TOOLS and timeout == 30
        executions.append((episode, source, entrypoint))
        if "miss" in source:
            episode.call("move", {"position": 0})
            return program.ProgramResult(stdout="target missed", error="unmet receipt")
        episode.call("move", {"position": 1})
        return program.ProgramResult(stdout="arrived")

    monkeypatch.setattr(_method, "run_program", fake)
    return executions


def test_cap_generates_and_executes_once(programs):
    episode = Episode()
    source = "move(position=1)"
    model = Model(source)
    result = cap.run_episode(episode, model, TOOLS)
    assert programs == [(episode, source, "script")]
    assert episode.finished and len(model.requests) == 1
    assert result["program_runs"][0]["program"] == source


def test_cap_synthesizes_recursive_missing_helpers_before_execution(programs):
    episode = Episode()
    model = Model(
        "outer(1)",
        "def outer(position):\n    return inner(position)",
        "def inner(position):\n    return move(position=position)",
    )
    result = cap.run_episode(episode, model, TOOLS)
    assert len(model.requests) == 3
    assert "definition named outer" in model.requests[1][0][-1]["content"]
    assert "definition named inner" in model.requests[2][0][-1]["content"]
    assert len(programs) == 1
    source = result["program_runs"][0]["program"]
    assert source.startswith("def inner(") and source.endswith("outer(1)")
    assert "def outer(position):" in source and programs[0][1] == source


def test_native_terminal_success_records_explicit_finish_but_program_failure_does_not(programs):
    class NativeTerminal(Episode):
        def call(self, tool, args, **kwargs):
            result = super().call(tool, args, **kwargs)
            self.finished = True
            return result

    completed = NativeTerminal()
    cap.run_episode(completed, None, TOOLS, artifact={"program": "move(position=1)"})
    assert completed.finish_calls == 1
    failed = Episode()
    cap.run_episode(failed, None, TOOLS, artifact={"program": "miss()"})
    assert failed.finish_calls == 0


def test_capx_m2_revises_from_rgb_and_public_failure_on_same_reset(programs):
    episode = Episode()
    model = Model("miss()", "REGENERATE\n```python\nmove(position=1)\n```", "FINISH")
    result = capx.run_episode(episode, model, TOOLS)
    assert programs == [(episode, "miss()", "script"), (episode, "move(position=1)", "script")]
    first, second, _ = model.requests
    assert "case-0-step-0" in first[0][-1]["content"][0]["text"]
    assert "case-0-step-1" in second[0][-1]["content"][0]["text"]
    assert second[0][-1]["content"][-1]["type"] == "image_url"
    assert "target missed" in second[0][-2]["content"]
    assert result["error"] is None and episode.finished


def test_aspire_repairs_then_replays_same_candidate_on_held_back_reset(programs):
    development = Development()
    model = Model("miss()", "move(position=1)")
    artifact = aspire.prepare(development, model, TOOLS)
    assert artifact == {"program": "move(position=1)"}
    assert [episode.case for episode, _, _ in programs] == [0, 1, 99]
    assert "target missed" in model.requests[1][0][2]["content"]
    assert programs[-1][1] == programs[-2][1] == artifact["program"]
    target = Episode(7)
    assert aspire.run_episode(target, None, TOOLS, artifact=artifact)["error"] is None
    assert target.finished and len(model.requests) == 2


def test_rax_explores_compiles_then_rehearses_main_on_fresh_reset(programs):
    development = Development()
    source = "def main(ctx):\n    ctx.call('move', {'position': 1})"
    call = {"id": "call-1", "type": "function", "function": {"name": "move", "arguments": '{"position":1}'}}
    model = Model([call], "Done exploring.", source)
    artifact = rax.prepare(development, model, TOOLS)
    assert artifact == {"program": source}
    assert model.requests[0][1] == [{"type": "function", "function": TOOLS.specs[0]}]
    assert model.requests[1][0][-2]["tool_call_id"] == "call-1"
    assert json.loads(model.requests[2][0][-1]["content"])["exploration"][0]["name"] == "move"
    assert [episode.case for episode, _, _ in development.runs] == [0, 99]
    assert [(episode.case, code, entry) for episode, code, entry in programs] == [(99, source, "main")]
    result = rax.run_episode(Episode(7), None, TOOLS, artifact=artifact)
    assert result["error"] is None and len(model.requests) == 3


def test_generated_program_refuses_to_launch_without_platform_isolation(monkeypatch):
    monkeypatch.setattr(program.sys, "platform", "unsupported")
    with pytest.raises(program.ProgramIsolationError, match="require sandbox-exec"):
        program.run_program(Episode(), TOOLS, "raise AssertionError('should never execute')")


def test_native_exception_escapes_program_runner(monkeypatch):
    failure = ValueError("native session failure")

    class FailingEpisode(Episode):
        def call(self, tool, args, **kwargs):
            raise failure

    class Child:
        stdin = SimpleNamespace(fileno=lambda: 0)
        stdout = io.BytesIO(b'{"op":"call","tool":"move","args":{},"observation_id":null,"intent":null}\n')

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def poll(self):
            return 0

    monkeypatch.setattr(program, "_sandbox_command", lambda: ["fixture"])
    monkeypatch.setattr(program.subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(program.os, "set_blocking", lambda *args: None)
    monkeypatch.setattr(program, "_send", lambda *args: None)
    with pytest.raises(ValueError) as caught:
        program.run_program(FailingEpisode(), TOOLS, "move()")
    assert caught.value is failure
