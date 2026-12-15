import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from alpha_agent.rigo.drivers.external import audit_tool_use, build_command, external_command, run_external
from alpha_agent.rigo.contracts import CONTRACT_VERSION


def _args(command, flag):
    return command[command.index(flag) + 1]


def test_codex_command_binds_one_server_and_disables_local_tools(tmp_path):
    config, output = tmp_path / "scene settings.json", tmp_path / "run"
    command = build_command("codex", "/bin/codex", cwd=tmp_path, config=config, case_id="case", output=output,
                            split="train", model="gpt-test", prompt="--still-a-prompt")
    assert command[:6] == ["/bin/codex", "-a", "never", "exec", "--ignore-user-config", "--ephemeral"]
    assert _args(command, "--sandbox") == "read-only"
    assert _args(command, "-C") == str(tmp_path)
    assert _args(command, "--model") == "gpt-test"
    assert command[-2:] == ["--", "--still-a-prompt"]
    assert [command[index + 1] for index, entry in enumerate(command) if entry == "--disable"] == [
        "shell_tool", "unified_exec", "apps", "plugins", "multi_agent", "image_generation", "view_image",
    ]
    server = tomllib.loads(_args(command, "-c"))["mcp_servers"]["rigo"]
    assert server["command"] == sys.executable
    assert server["args"] == ["-m", "alpha_agent.cli", "rigo", "serve-mcp", "--config", str(config), "--case-id",
                              "case", "--output", str(output), "--split", "train"]
    assert server["required"] is True
    assert server["default_tools_approval_mode"] == "approve"


def test_claude_command_limits_tools_with_default_permissions(tmp_path):
    config, output = tmp_path / "settings.json", tmp_path / "run"
    with external_command("claude", "/bin/claude", config=config, case_id="case", output=output) as (command, cwd):
        assert cwd.is_dir() and cwd != tmp_path
        assert command[:3] == ["/bin/claude", "-p", "--restricted"]
        assert "--strict-mcp-config" in command
        assert _args(command, "--output-format") == "stream-json"
        assert _args(command, "--tools") == ""
        assert _args(command, "--allowedTools") == "mcp__rigo__*"
        assert _args(command, "--permission-mode") == "default"
        assert _args(command, "--permission-prompts") == "none"
        assert not any("dangerously" in item for item in command)
        server = json.loads(_args(command, "--mcp-config"))["mcpServers"]
        assert set(server) == {"rigo"}
        assert server["rigo"]["args"][2:4] == ["rigo", "serve-mcp"]
        assert json.loads(_args(command, "--settings"))["allowedMcpServers"] == [
            {"serverCommand": [sys.executable, *server["rigo"]["args"]]},
        ]
    assert not cwd.exists()


def _event(driver, name="rigo"):
    if driver == "codex":
        return {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": name, "tool": "observe"}}
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": f"mcp__{name}__observe"}]}}


def _write_native(artifact, **overrides):
    episode = artifact / "native" / "episodes" / "00000"
    episode.mkdir(parents=True)
    data = {"case_id": "relay", "contract": CONTRACT_VERSION, "status": "completed", "calls": 2,
            "score": {"success": False}, **overrides}
    (episode / "result.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("driver", ["codex", "claude"])
def test_run_persists_raw_streams_and_uses_only_native_score(driver, tmp_path, monkeypatch):
    config, output = tmp_path / "config.json", tmp_path / "case"
    config.write_text(json.dumps({"backend": "alphagym", "simulator": {"source_root": "../alpha_gym"},
                                  "reliability": {"grasp": "data/grasp.json"}}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = (_event(driver), {"type": "result", "text": "I succeeded", "success": True})
    expected_stdout = "".join(f"{json.dumps(event)}\n" for event in events).encode()
    execute = []

    def run(command, **options):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="client 2.0\n")
        execute.append((command, options["cwd"]))
        assert options["stdin"] is subprocess.DEVNULL and options["check"] is False
        options["stdout"].write(expected_stdout)
        options["stderr"].write(b"diagnostic\n")
        _write_native(output)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("alpha_agent.rigo.drivers.external.subprocess.run", run)
    result = run_external(driver, config=config, case_id="relay", output=output, executable=f"/bin/{driver}")
    assert len(execute) == 1 and not execute[0][1].exists()
    assert result["status"] == "completed" and result["rigo_only"]
    assert result["client_version"] == "client 2.0"
    assert result["native_result"]["score"] == {"success": False}
    assert Path(result["stdout"]).read_bytes() == expected_stdout
    assert Path(result["stderr"]).read_bytes() == b"diagnostic\n"
    assert json.loads((output / "external-result.json").read_text()) == result
    staged = json.loads((output / "server.json").read_text())
    assert Path(staged["simulator"]["source_root"]).resolve() == tmp_path.parent / "alpha_gym"
    assert staged["reliability"]["grasp"] == str(tmp_path / "data/grasp.json")


@pytest.mark.parametrize(("scenario", "expected"), [
    ("missing", "missing_episode_evidence"), ("wrong_case", "invalid_episode_evidence"),
    ("foreign_tool", "unqualified_tool_use"), ("timeout", "client_timeout"),
])
def test_runner_preserves_failures_without_believing_client_text(tmp_path, monkeypatch, scenario, expected):
    config, output = tmp_path / "config.json", tmp_path / "case"
    config.write_text('{"backend":"alphagym"}', encoding="utf-8")

    def run(command, **options):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="codex 1.0\n")
        event = _event("codex", "foreign" if scenario == "foreign_tool" else "rigo")
        options["stdout"].write((json.dumps(event) + "\n").encode())
        if scenario == "timeout":
            raise subprocess.TimeoutExpired(command, 3)
        if scenario != "missing":
            _write_native(output, case_id="other" if scenario == "wrong_case" else "relay")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("alpha_agent.rigo.drivers.external.subprocess.run", run)
    result = run_external("codex", config=config, case_id="relay", output=output, executable="/bin/codex", timeout=3)
    assert result["status"] == expected
    assert (output / "stdout.jsonl").stat().st_size > 0
    assert (output / "stderr.log").is_file()


def test_malformed_stdout_is_not_rigo_only(tmp_path):
    stream = tmp_path / "stdout.jsonl"
    stream.write_text(json.dumps(_event("claude")) + "\nnot-json\n", encoding="utf-8")
    assert audit_tool_use("claude", stream) == {"valid": False, "saw_rigo_tools": True, "other_tools": [], "rigo_only": False}
