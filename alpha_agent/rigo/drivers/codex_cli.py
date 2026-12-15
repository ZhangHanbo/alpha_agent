"""Use an authenticated Codex CLI as an isolated, stateless inference transport."""

from base64 import b64decode
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, time
import tomllib

from ..core.digest import fingerprint
from .chat import ChatClient, ChatResult

_DISABLED = (
    "shell_tool",
    "unified_exec",
    "plugins",
    "hooks",
    "multi_agent",
    "multi_agent_v2",
    "apps",
    "browser_use",
    "computer_use",
    "view_image",
    "image_generation",
    "memories",
)
_CLI_ENV = (
    "HOME",
    "CODEX_HOME",
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)


def _configured_model():
    home = Path(os.getenv("CODEX_HOME", str(Path.home() / ".codex")))
    try:
        with (home / "config.toml").open("rb") as stream:
            return tomllib.load(stream).get("model")
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class CodexProfile:
    model: str | None = None
    revision: str | None = None
    images: bool = True
    tool_calls: bool = True
    timeout_s: float = 120
    reasoning_effort: str = "low"
    cli_path: str | None = None

    def __post_init__(self):
        if self.model is None:
            object.__setattr__(self, "model", _configured_model())
        if not isinstance(self.model, str) or not self.model.strip() or self.model.startswith("-"):
            raise ValueError("Specify a Codex model or set model in the local Codex config")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Invalid Codex revision")
        if type(self.images) is not bool or type(self.tool_calls) is not bool:
            raise ValueError("Codex capabilities must be Boolean")
        if type(self.timeout_s) not in (int, float) or not isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Invalid Codex timeout")
        if self.reasoning_effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError("Invalid Codex reasoning effort")
        if self.cli_path is not None and (not isinstance(self.cli_path, str) or not self.cli_path.strip()):
            raise ValueError("Invalid Codex CLI path")


def _prompt(messages, tools, tool_choice, directory):
    images = []
    history = deepcopy(messages)
    for message in history:
        blocks = message.get("content")
        if not isinstance(blocks, list):
            continue
        for index, block in enumerate(blocks):
            if block.get("type") != "image_url":
                continue
            prefix, _, data = block["image_url"]["url"].partition(",")
            suffix = {"data:image/png;base64": "png", "data:image/jpeg;base64": "jpg"}.get(prefix)
            if not suffix or not data or len(data) > 8 << 20 or len(images) >= 36:
                raise ValueError("Codex accepts bounded inline JPEG or PNG observations only")
            image = directory / f"observation-{len(images) + 1}.{suffix}"
            image.write_bytes(b64decode(data, validate=True))
            images.append(image)
            blocks[index] = {"type": "text", "text": f"Attached image {len(images)}"}
    directive = "Respond with text only."
    if tools:
        directive = (
            "Propose a single function in name with its exact JSON object encoded as a string in arguments_json. "
            "Leave text empty when calling a function."
        )
        if tool_choice != "required":
            directive += " If completing without a call is requested, set name to an empty string and return text."
    request = {"messages": history, "functions": [tool["function"] for tool in tools or ()]}
    return (
        "Act as a chat completion model for the supplied dialogue. Use only the supplied messages and images. "
        "Do not run commands or call external tools. " + directive + "\n" + json.dumps(request, allow_nan=False)
    ).encode(), images


def _command(profile, directory, images, tools):
    cli = profile.cli_path or os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex"
    executable = shutil.which(cli)
    if not executable:
        raise ValueError("Codex CLI is unavailable")
    command = [
        str(Path(executable).absolute()),
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--json",
        "--model",
        profile.model,
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "mcp_servers={}",
        "-c",
        f'model_reasoning_effort="{profile.reasoning_effort}"',
    ]
    for feature in _DISABLED:
        command.extend(["--disable", feature])
    if tools:
        path = directory / "response.json"
        fields = {"text": {"type": "string"}, "arguments_json": {"type": "string"}, "name": {"type": "string"}}
        schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
        path.write_text(json.dumps(schema), encoding="utf-8")
        command.extend(["--output-schema", str(path)])
    for image in images:
        command.extend(["--image", str(image)])
    return [*command, "-"]


def _invoke(command, prompt, directory, timeout, cancelled):
    deadline = monotonic() + timeout
    with subprocess.Popen(
        command,
        cwd=directory,
        env={key: os.environ[key] for key in _CLI_ENV if key in os.environ},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as child:
        try:
            while (remaining := deadline - monotonic()) > 0:
                if cancelled and cancelled():
                    raise RuntimeError("Codex model request cancelled")
                try:
                    output, _ = child.communicate(input=prompt, timeout=min(remaining, 0.1))
                    if child.returncode:
                        raise RuntimeError(f"Codex CLI inference failed with exit status {child.returncode}")
                    return output
                except subprocess.TimeoutExpired:
                    prompt = None
            raise RuntimeError("Codex model request timed out")
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)


def _events(output):
    text = usage = None
    if len(output) > 8 << 20:
        raise ValueError("Excessive Codex response")
    for line in output.splitlines():
        event = json.loads(line)
        # CLI emits non-terminal "error" events while reconnecting. A completed
        # turn with usage and an assistant message is still mandatory.
        if event["type"] == "turn.failed":
            raise RuntimeError("Codex model request failed")
        if event["type"].startswith("item."):
            item = event["item"]
            if item["type"] not in ("agent_message", "reasoning"):
                raise ValueError("Unexpected Codex activity in inference-only mode")
            if item["type"] == "agent_message" and event["type"] == "item.completed":
                text = item["text"]
        if event["type"] == "turn.completed":
            usage = {k: v for k, v in event.get("usage", {}).items() if k.endswith("_tokens") and type(v) is int}
    if usage is None or not isinstance(text, str) or not text.strip():
        raise ValueError("Incomplete Codex response")
    return text, usage


class CodexClient(ChatClient):
    """Share the API modality canary and cancellation scope, never an HTTP credential."""

    def __init__(self, profile: CodexProfile):
        self.profile = profile
        self.cancelled = None
        self.audit = []

    @property
    def identity(self):
        return {
            "protocol": "codex-exec-json",
            "transport": "codex_cli",
            "model": self.profile.model,
            "revision": self.profile.revision,
            "images": self.profile.images,
            "tool_calls": self.profile.tool_calls,
            "reasoning_effort": self.profile.reasoning_effort,
        }

    def complete(self, messages, *, tools=None, tool_choice=None):
        if tools and not self.profile.tool_calls:
            raise ValueError("The Codex profile does not enable structured tool calls")
        if self.cancelled and self.cancelled():
            raise RuntimeError("Codex model request cancelled")
        started_s, start = time(), monotonic()
        with TemporaryDirectory(prefix="rigo-codex-") as root:
            directory = Path(root)
            prompt, images = _prompt(messages, tools, tool_choice, directory)
            if images and not self.profile.images:
                raise ValueError("The Codex profile does not enable images")
            command = _command(self.profile, directory, images, tools)
            output = _invoke(command, prompt, directory, self.profile.timeout_s, self.cancelled)
        text, usage = _events(output)
        calls = ()
        if tools:
            response = json.loads(text)
            name, text = response["name"], response["text"]
            if (
                not isinstance(name, str)
                or not isinstance(text, str)
                or not isinstance(response["arguments_json"], str)
            ):
                raise ValueError("Invalid Codex function response")
            if name:
                function = {"name": name, "arguments": response["arguments_json"]}
                calls = ({"id": f"codex-{len(self.audit)}", "type": "function", "function": function},)
            elif tool_choice == "required" or not text.strip():
                raise ValueError("A Codex function was required")
        self.audit.append(
            {
                "prompt_sha256": fingerprint(messages),
                "usage": usage,
                "model": self.profile.model,
                "started_s": started_s,
                "latency_s": monotonic() - start,
            }
        )
        return ChatResult(text, calls, usage, self.profile.model)
