"""Probe selectable model transports without contacting a provider or reading a real login."""

import json
import sys

import httpx
import pytest

from alpha_agent.rigo.app.inference import api_client
from alpha_agent.rigo.drivers.codex_cli import CodexClient, CodexProfile, _events


def _cli(tmp_path, source):
    path = tmp_path / "fake-codex"
    path.write_text(f"#!{sys.executable}\n" + source)
    path.chmod(0o700)
    return str(path)


def test_codex_profile_inherits_only_model_and_uses_an_isolated_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "never-in-a-child")
    (tmp_path / "config.toml").write_text('model="test-only"\n[mcp_servers.sensitive]\ncommand="unavailable"')
    executable = _cli(
        tmp_path,
        """
import sys, json, os
from pathlib import Path
args = sys.argv
assert 'OPENAI_API_KEY' not in os.environ and os.environ['CODEX_HOME'] != os.getcwd()
assert all(flag in args for flag in ['--ignore-user-config','--ephemeral','--sandbox','read-only','--ignore-rules'])
assert args[args.index('--model')+1]=='test-only' and 'mcp_servers={}' in args
assert '--disable' in args and 'shell_tool' in args
prompt = sys.stdin.read()
assert 'never-in-a-child' not in prompt and 'base64,' not in prompt
if '--output-schema' in args:
    image = Path(args[args.index('--image')+1])
    assert image.parent.resolve() == Path.cwd() and image.read_bytes().startswith(b'\\x89PNG')
    text = json.dumps({'text':'','name':'acknowledge','arguments_json':json.dumps({'color':'blue'})})
else:
    text = 'authorized reply'
print(json.dumps({'type':'error','message':'reconnecting'}))
print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':text}}))
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':8,'output_tokens':2,'other':'private'}}))
""",
    )
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"api_models": {"vlm": {"transport": "codex_cli", "cli_path": executable}}}))
    client = api_client("vlm", local)
    client.preflight()
    result = client.complete([{"role": "user", "content": "hello"}])
    assert result.text == "authorized reply" and result.tool_calls == ()
    assert client.identity["model"] == "test-only" and len(client.audit) == 2
    assert result.usage == {"input_tokens": 8, "output_tokens": 2}
    assert all(row["latency_s"] > 0 and row["started_s"] > 0 for row in client.audit)
    assert "never-in-a-child" not in json.dumps([client.identity, client.audit])


def test_codex_timeout_cancellation_and_tool_rejection(tmp_path):
    executable = _cli(tmp_path, "from time import sleep\nsleep(5)\n")
    client = CodexClient(CodexProfile("fixture", cli_path=executable, timeout_s=0.1))
    with pytest.raises(RuntimeError, match="timed out"):
        client.complete([])
    with client.cancel_when(lambda: True), pytest.raises(RuntimeError, match="cancelled"):
        client.complete([])
    with pytest.raises(ValueError, match="Unexpected"):
        _events(b'{"type":"item.started","item":{"type":"command_execution"}}')
    with pytest.raises(ValueError, match="Incomplete"):
        _events(b'{"type":"error","message":"disconnected"}')
    assert not client.audit


@pytest.mark.parametrize("transport", ["vllm", "commercial_api"])
def test_http_transport_is_explicit_without_exposing_credentials(transport, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_TEST_KEY", "secret")
    profile = {"base_url": "https://test.invalid/v1", "model": "fixture", "images": True, "tool_calls": True}
    if transport == "commercial_api":
        profile["key_env"] = "MODEL_TEST_KEY"
    path = tmp_path / "local.json"
    path.write_text(json.dumps({"api_models": {"unit": {**profile, "transport": transport}}}))
    client = api_client("unit", path)

    def respond(request):
        assert str(request.url) == "https://test.invalid/v1/chat/completions"
        expected = "Bearer secret" if transport == "commercial_api" else None
        assert request.headers.get("Authorization") == expected
        body = json.loads(request.content)
        assert body["tool_choice"] == "required" and body["model"] == "fixture"
        assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        fn = {"name": "acknowledge", "arguments": json.dumps({"color": "blue"})}
        message = {"tool_calls": [{"id": "test", "type": "function", "function": fn}]}
        choice = {"message": message, "finish_reason": "tool_calls"}
        return httpx.Response(200, json={"model": "fixture", "choices": [choice], "usage": {"total_tokens": 42}})

    client.transport = httpx.MockTransport(respond)
    client.preflight()
    assert client.identity["transport"] == transport and client.identity["returned_model"] == "fixture"
    assert client.audit[0]["usage"]["total_tokens"] == 42
    assert "secret" not in json.dumps([client.identity, client.audit])
