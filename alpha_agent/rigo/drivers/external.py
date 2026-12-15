"""Run an external planner against one bound Rigo simulation episode."""

from contextlib import contextmanager, nullcontext, suppress
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic

from ..contracts.events import EventKind
from ..recording.artifacts import read_json, write_new_json

from ..contracts import CONTRACT_VERSION


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DRIVERS = {"codex", "claude"}
_SIMULATOR_PATHS = ("runtime_python", "source_root", "config_root", "rpent_root")
_PROVIDER_PATHS = ("runtime_python", "source_root", "checkpoint")
_CODEX_DISABLED = ("shell_tool", "unified_exec", "apps", "plugins", "multi_agent", "image_generation", "view_image")

DEFAULT_PROMPT = (
    "Complete the current Rigo simulation task using only the tools from the rigo MCP server. "
    "Start with observe to read the goal, public images, and available actions. Use the latest observation ID "
    "and a unique request ID for each new decision. Use receipts and fresh images to verify progress and to "
    "recover from known failures. Gather evidence when an effect is uncertain. Call finish when done or when "
    "the task cannot advance. The simulator records the task outcome."
)


def _server(config, case_id, output, split):
    env = {"PYTHONPATH": str(_PROJECT_ROOT)}
    managed = os.environ.get("RIGO_MANAGED_POLICY")
    if managed:
        env["RIGO_MANAGED_POLICY"] = str(Path(managed).expanduser().absolute())
    return {
        "command": sys.executable,
        "args": [
            "-m",
            "alpha_agent.cli",
            "rigo",
            "serve-mcp",
            "--config",
            str(config),
            "--case-id",
            case_id,
            "--output",
            str(output),
            "--split",
            split,
        ],
        "env": env,
    }


def _codex_args(executable, cwd, settings):
    argv = [
        str(executable),
        "-a",
        "never",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--json",
        "-C",
        str(cwd),
        "-c",
        f"mcp_servers.rigo={settings}",
        "-c",
        'web_search="disabled"',
    ]
    for feature in _CODEX_DISABLED:
        argv.extend(("--disable", feature))
    return argv


def build_command(
    driver, executable, *, cwd, config, case_id, output, split="development", model=None, prompt=DEFAULT_PROMPT
):
    """Build argv without a shell, with a single ordered stdio server configuration."""
    settings = _server(config, case_id, output, split)
    if driver == "codex":
        command, args, env = (settings[key] for key in ("command", "args", "env"))
        environment = ",".join(f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in env.items())
        inline = (
            f"{{command={json.dumps(command, ensure_ascii=False)},args={json.dumps(args, ensure_ascii=False)},"
            f"env={{{environment}}},"
            'required=true,startup_timeout_sec=90,tool_timeout_sec=330,default_tools_approval_mode="approve"}'
        )
        argv = _codex_args(executable, cwd, inline)
    elif driver == "claude":
        mcp = {"mcpServers": {"rigo": {"type": "stdio", **settings}}}
        allowed = {"allowedMcpServers": [{"serverCommand": [settings["command"], *settings["args"]]}]}
        argv = [
            str(executable),
            "-p",
            "--restricted",
            "--no-chrome",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps(mcp),
            "--settings",
            json.dumps(allowed),
            "--tools",
            "",
            "--allowedTools",
            "mcp__rigo__*",
            "--permission-mode",
            "default",
            "--permission-prompts",
            "none",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
    else:
        raise ValueError(f"Unknown Rigo external driver {driver!r}")
    if model is not None:
        argv.extend(("--model", model))
    return [*argv, "--", prompt]


@contextmanager
def external_command(driver, executable, **options):
    """Keep the external CLI's working directory separate from the repo and run artifacts."""
    with tempfile.TemporaryDirectory(prefix=f"rigo-{driver}-") as directory:
        cwd = Path(directory)
        yield build_command(driver, executable, cwd=cwd, **options), cwd


def _absolute_paths(mapping, keys):
    for key in keys:
        if key in mapping:
            mapping[key] = str(Path(mapping[key]).expanduser().absolute())


def _stage_config(config, output):
    settings = read_json(config)
    _absolute_paths(settings.get("simulator", {}), _SIMULATOR_PATHS)
    for provider in settings.get("tools", {}).get("providers", {}).values():
        _absolute_paths(provider, _PROVIDER_PATHS)
    reliability = settings.get("reliability", {})
    _absolute_paths(reliability, reliability)
    write_new_json(output, settings)


def _codex_calls(event):
    item = event.get("item")
    if not isinstance(item, dict):
        return ()
    kind = item.get("type")
    if kind == "mcp_tool_call":
        server = item.get("server")
        if server == "rigo" and isinstance(item.get("tool"), str) and item["tool"]:
            return (f"mcp__rigo__{item['tool']}",)
        return (f"mcp_server:{server}",)
    if kind in {"agent_message", "reasoning", "todo_list", "error"}:
        return ()
    return (f"codex_item:{kind}",)


def _claude_calls(event):
    if event.get("type") != "assistant":
        return ()
    message = event.get("message", {})
    if not isinstance(message, dict) or not isinstance(message.get("content", []), list):
        raise ValueError("Invalid assistant event")
    return tuple(
        block.get("name", "unknown_tool")
        for block in message.get("content", [])
        if isinstance(block, dict) and block.get("type") in {"tool_use", "server_tool_use"}
    )


def audit_tool_use(driver, log_path):
    """Audit tool use from structured events without reading agent success claims."""
    extract = {"codex": _codex_calls, "claude": _claude_calls}[driver]
    seen_rigo = False
    other = set()
    valid = True
    try:
        with log_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                    raise ValueError("Invalid client event")
                for tool in extract(event):
                    if isinstance(tool, str) and tool.startswith("mcp__rigo__") and len(tool) > len("mcp__rigo__"):
                        seen_rigo = True
                    else:
                        other.add(tool if isinstance(tool, str) else "unknown_tool")
    except (OSError, TypeError, ValueError):
        valid = False
    return {
        "valid": valid,
        "saw_rigo_tools": seen_rigo,
        "other_tools": sorted(other),
        "rigo_only": valid and seen_rigo and not other,
    }


def _native_result(directory, case_id):
    path = directory / "episodes" / "00000" / "result.json"
    if not path.is_file():
        return None, "missing_episode_evidence"
    try:
        result = read_json(path)
        if (
            not isinstance(result, dict)
            or result.get("contract") != CONTRACT_VERSION
            or result.get("case_id") != case_id
            or result.get("status") not in {"completed", "infrastructure_error"}
            or type(result.get("calls")) is not int
            or result["calls"] < 0
            or not isinstance(result.get("score"), dict)
            or type(result["score"].get("success")) is not bool
        ):
            raise ValueError("Invalid evaluator result")
    except (OSError, TypeError, ValueError):
        return None, "invalid_episode_evidence"
    return result, result["status"]


def _client_version(executable):
    try:
        result = subprocess.run(
            [str(executable), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None


def _attached_command(driver, executable, *, cwd, url, timeout, model, prompt, reasoning_effort=None):
    seconds = max(330, int(timeout) + 1)
    if driver == "codex":
        inline = (
            f'{{url={json.dumps(url)},bearer_token_env_var="RIGO_MCP_TOKEN",'
            f"required=true,startup_timeout_sec=90,tool_timeout_sec={seconds},"
            'default_tools_approval_mode="approve"}'
        )
        argv = _codex_args(executable, cwd, inline)
        if reasoning_effort is not None:
            argv.extend(("-c", f"model_reasoning_effort={json.dumps(reasoning_effort)}"))
    else:
        mcp = {
            "mcpServers": {
                "rigo": {
                    "type": "http",
                    "url": url,
                    "timeout": seconds * 1000,
                    "headers": {"Authorization": "Bearer ${RIGO_MCP_TOKEN}"},
                }
            }
        }
        argv = [
            str(executable),
            "-p",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps(mcp),
            "--tools",
            "",
            "--allowedTools",
            "mcp__rigo__*",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
    if model is not None:
        argv.extend(("--model", model))
    return [*argv, "--", prompt]


def _audit_event(event):
    """Project Codex events to call identities without result bodies or model prose."""
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        return None
    audit = {"type": event["type"]}
    item = event.get("item")
    if isinstance(item, dict):
        audit["item"] = {key: item[key] for key in ("type", "id", "server", "tool", "status") if key in item}
        arguments = item.get("arguments")
        if isinstance(arguments, dict) and isinstance(request := arguments.get("request_id"), str):
            audit["item"]["arguments"] = {"request_id": request}
    return audit


def _claude_audit_event(event):
    """Keep tool identities and terminal replies out of Claude's prose transcript."""
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        return None
    kind = event["type"]
    if kind not in {"assistant", "user"}:
        return {"type": kind}
    message = event.get("message")
    if not isinstance(message, dict) or not isinstance(content := message.get("content"), list):
        return None
    blocks = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in {"tool_use", "server_tool_use"}:
            fields = {key: block[key] for key in ("type", "id", "name") if key in block}
            arguments = block.get("input")
            if isinstance(arguments, dict) and isinstance(request := arguments.get("request_id"), str):
                fields["input"] = {"request_id": request}
            blocks.append(fields)
        elif block.get("type") == "tool_result":
            blocks.append({key: block[key] for key in ("type", "tool_use_id", "is_error") if key in block})
    return {"type": kind, "message": {"content": blocks}}


def _stream_event(line, output, capture_content, driver):
    try:
        event = json.loads(line)
    except (UnicodeError, ValueError):
        event = None
    if capture_content:
        output.write(line)
    else:
        event = _claude_audit_event(event) if driver == "claude" else _audit_event(event)
        output.write((json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8"))
    output.flush()
    return event


def _stream_client(pipe, output, bundle, capture_content=True, driver="codex"):
    last_request = None
    for line in pipe:
        event = _stream_event(line, output, capture_content, driver)
        if not isinstance(event, dict):
            continue
        item = event.get("item", {})
        item = item if isinstance(item, dict) else {}
        event_type = event.get("type")
        if event_type in {"item.started", "item.completed"} and item.get("type") == "mcp_tool_call":
            args = item.get("arguments")
            request = args.get("request_id") if isinstance(args, dict) else None
            if isinstance(request, str):
                last_request = request
            kind = EventKind.AGENT_REQUESTED if event_type == "item.started" else EventKind.AGENT_RESPONDED
            bundle.emit(
                kind,
                {"tool": item.get("tool"), "status": item.get("status"), "client_item": item.get("id")},
                request_id=request if isinstance(request, str) else None,
            )
        elif capture_content and item.get("type") in {"agent_message", "reasoning"} and event_type == "item.completed":
            bundle.emit(
                EventKind.AGENT_MESSAGE, {"text": item.get("text"), "kind": item["type"]}, request_id=last_request
            )
        elif event_type == "assistant" and isinstance(event.get("message"), dict):
            blocks = event["message"].get("content", [])
            for block in blocks if isinstance(blocks, list) else ():
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
                    request = block["input"].get("request_id")
                    if isinstance(request, str):
                        last_request = request
                    bundle.emit(
                        EventKind.AGENT_REQUESTED,
                        {"tool": block.get("name"), "client_item": block.get("id")},
                        request_id=request if isinstance(request, str) else None,
                    )
                elif capture_content and block.get("type") in {"text", "thinking"}:
                    bundle.emit(
                        EventKind.AGENT_MESSAGE,
                        {"text": block.get("text", block.get("thinking")), "kind": block["type"]},
                        request_id=last_request,
                    )
        elif event_type == "error":
            bundle.emit(EventKind.AGENT_ERROR, {"message": event.get("message")}, request_id=last_request)


def _find_executable(driver):
    path = shutil.which(driver)
    if path is None:
        candidate = Path.home() / ".local" / "bin" / driver
        if candidate.is_file() and os.access(candidate, os.X_OK):
            path = str(candidate)
    if path is None:
        raise RuntimeError(f"The {driver} CLI is required for this Rigo external driver")
    return path


def preflight_teacher_cli(driver):
    """Verify the installed teacher CLI and its existing login before recording a run."""
    auth_command = {"codex": ("login", "status"), "claude": ("auth", "status")}[driver]
    executable = _find_executable(driver)
    version = _client_version(executable)
    if not version:
        raise RuntimeError(f"The {driver} CLI did not report a version")
    try:
        status = subprocess.run(
            [executable, *auth_command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Could not check {driver} CLI authentication") from error
    if status.returncode != 0:
        raise RuntimeError(f"The {driver} teacher CLI must be signed in before collection")
    return executable, version


def run_attached(
    driver,
    *,
    url,
    token,
    bundle,
    timeout=900,
    model=None,
    prompt=DEFAULT_PROMPT,
    executable=None,
    should_stop=None,
    reasoning_effort=None,
    capture_content=True,
):
    """Stream a real external client into the console-owned episode bundle."""
    if driver not in _DRIVERS or type(timeout) not in {int, float} or not isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid attached external client configuration")
    if driver != "codex" and reasoning_effort is not None:
        raise ValueError("The configured CLI reasoning effort requires Codex")
    agent = bundle.directory / "agent"
    agent.mkdir(exist_ok=True)
    stdout_path, stderr_path = agent / "stdout.jsonl", agent / "stderr.log"
    executable = executable or _find_executable(driver)
    version = _client_version(executable)
    identity = {"driver": driver, "version": version, "model": model}
    inputs = {"driver": driver, "model": model, "prompt": prompt}
    if reasoning_effort is not None:
        identity["reasoning_effort"] = reasoning_effort
        inputs["reasoning_effort"] = reasoning_effort
    bundle.update_provenance({"external_client": identity})
    bundle.append_agent_record("inputs.jsonl", inputs)
    env = {**os.environ, "RIGO_MCP_TOKEN": token, "CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS": "0"}
    status = None
    with (
        tempfile.TemporaryDirectory(prefix=f"rigo-{driver}-") as cwd,
        stdout_path.open("xb") as stdout,
        stderr_path.open("xb") if capture_content else nullcontext(subprocess.DEVNULL) as stderr,
    ):
        argv = _attached_command(
            driver,
            executable,
            cwd=cwd,
            url=url,
            timeout=timeout,
            model=model,
            prompt=prompt,
            reasoning_effort=reasoning_effort,
        )
        with subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
        ) as process:
            reader = Thread(
                target=_stream_client,
                args=(process.stdout, stdout, bundle, capture_content, driver),
                daemon=True,
            )
            reader.start()
            deadline = monotonic() + timeout
            try:
                while process.poll() is None:
                    if should_stop is not None and should_stop():
                        status = "operator_stop"
                        break
                    if monotonic() >= deadline:
                        status = "client_timeout"
                        break
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=min(0.1, max(0, deadline - monotonic())))
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                reader.join(timeout=2)
            exit_code = process.returncode
    audit = audit_tool_use(driver, stdout_path)
    if status is None:
        status = "client_failed" if exit_code else "completed" if audit["rigo_only"] else "unqualified_tool_use"
    return {"status": status, "exit_code": exit_code, "client_version": version, **audit}


def run_external(
    driver,
    *,
    config,
    case_id,
    output,
    split="development",
    model=None,
    timeout=900,
    prompt=DEFAULT_PROMPT,
    executable=None,
):
    """Persist raw client logs and accept task outcomes only from the one native result."""
    if driver not in _DRIVERS:
        raise ValueError(f"Unknown Rigo external driver {driver!r}")
    if type(timeout) not in {int, float} or not isfinite(timeout) or timeout <= 0:
        raise ValueError("External client timeout must be finite and positive")
    if executable is None:
        executable = _find_executable(driver)
    output = Path(output).expanduser().absolute()
    output.mkdir(parents=True)
    server_config, native = output / "server.json", output / "native"
    _stage_config(config, server_config)
    stdout_path, stderr_path = output / "stdout.jsonl", output / "stderr.log"
    version = _client_version(executable)
    status = None
    with (
        external_command(
            driver,
            executable,
            config=server_config,
            case_id=case_id,
            output=native,
            split=split,
            model=model,
            prompt=prompt,
        ) as (argv, cwd),
        stdout_path.open("xb") as stdout,
        stderr_path.open("xb") as stderr,
    ):
        try:
            process = subprocess.run(
                argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=timeout, check=False
            )
            exit_code = process.returncode
        except subprocess.TimeoutExpired:
            exit_code, status = 124, "client_timeout"
        except OSError:
            exit_code, status = 127, "client_start_failed"

    audit = audit_tool_use(driver, stdout_path)
    native_result, native_status = _native_result(native, case_id)
    if status is None:
        if exit_code != 0:
            status = "client_failed"
        elif native_result is None:
            status = native_status
        elif not audit["rigo_only"]:
            status = "unqualified_tool_use"
        else:
            status = native_status
    result = {
        "driver": driver,
        "model": model,
        "client_version": version,
        "case_id": case_id,
        "split": split,
        "exit_code": exit_code,
        "status": status,
        **audit,
        "native_result": native_result,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
    write_new_json(output / "external-result.json", result)
    return result
