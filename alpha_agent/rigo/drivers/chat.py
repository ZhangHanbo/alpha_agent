"""One OpenAI-compatible completion client for hosted harnesses."""

from asyncio import CancelledError, create_task, run, timeout, wait
from base64 import b64encode
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import json
from math import isfinite
import os
from time import monotonic, time
from urllib.parse import urlsplit

from ..core.digest import fingerprint


@dataclass(frozen=True)
class ChatProfile:
    base_url: str
    model: str
    key_env: str | None = None
    images: bool = False
    tool_calls: bool = False
    timeout_s: float = 60
    max_tokens: int = 2048
    temperature: float | None = None
    revision: str | None = None
    token_parameter: str = "max_tokens"

    def __post_init__(self):
        if not isinstance(self.base_url, str) or not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("A chat profile requires a base URL and model ID")
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("Use an HTTP(S) base URL without embedded credentials, query, or fragment")
        if self.key_env is not None and (not isinstance(self.key_env, str) or not self.key_env.isidentifier()):
            raise ValueError("key_env must name an environment variable")
        if type(self.images) is not bool or type(self.tool_calls) is not bool:
            raise ValueError("Model capabilities must be Boolean")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("The model revision must be a nonempty string")
        if type(self.timeout_s) not in (float, int) or not isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("The model timeout must be finite and positive")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("The model token budget must be positive")
        if self.token_parameter not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("token_parameter must be max_tokens or max_completion_tokens")
        if self.temperature is not None and (
            type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("Model temperature must be between zero and two")

    @property
    def endpoint(self):
        base = self.base_url.rstrip("/")
        return base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"


@dataclass(frozen=True)
class ChatResult:
    text: str
    tool_calls: tuple[dict, ...]
    usage: dict
    model: str | None


def _result(value):
    try:
        (choice,) = value["choices"]
        message = choice["message"]
        finish = choice["finish_reason"]
        text = message.get("content") or ""
        calls = tuple(message.get("tool_calls") or ())
    except (AttributeError, TypeError, ValueError, KeyError) as error:
        raise ValueError("The model endpoint returned an invalid Chat Completions response") from error
    if finish not in {"stop", "tool_calls"}:
        raise ValueError(f"The model response did not complete ({finish!r})")
    if not isinstance(text, str) or not (text.strip() or calls) or (finish == "tool_calls" and not calls):
        raise ValueError("The model returned no complete text or calls")
    for call in calls:
        if (
            not isinstance(call, dict)
            or call.get("type") != "function"
            or not isinstance(call.get("id"), str)
            or not call["id"]
            or not isinstance(call.get("function"), dict)
            or not call["function"].get("name")
            or not isinstance(call["function"].get("arguments"), str)
        ):
            raise ValueError("The model returned an invalid tool call")
    usage = value.get("usage") or {}
    if not isinstance(usage, dict):
        raise ValueError("The model returned invalid usage")
    return ChatResult(text, calls, usage, value.get("model"))


class ChatClient:
    """Validate model responses before the harness can act on them."""

    transport_kind: str | None = None

    def __init__(self, profile: ChatProfile, *, transport=None, cancelled=None):
        self.profile = profile
        self.transport = transport
        self.cancelled = cancelled
        self.model_identity = None
        self.audit = []
        self._key = os.environ.get(profile.key_env) if profile.key_env else None
        if profile.key_env and not self._key:
            raise ValueError(f"Missing model credential environment variable {profile.key_env}")

    @property
    def identity(self):
        return {
            "protocol": "openai-chat-completions",
            **({"transport": self.transport_kind} if self.transport_kind else {}),
            "endpoint": self.profile.endpoint,
            "model": self.profile.model,
            "returned_model": self.model_identity,
            "revision": self.profile.revision,
            "images": self.profile.images,
            "tool_calls": self.profile.tool_calls,
            "max_tokens": self.profile.max_tokens,
            "token_parameter": self.profile.token_parameter,
            "temperature": self.profile.temperature,
        }

    @contextmanager
    def cancel_when(self, condition):
        existing = self.cancelled
        self.cancelled = condition if existing is None else lambda: existing() or condition()
        try:
            yield
        finally:
            self.cancelled = existing

    def complete(self, messages, *, tools=None, tool_choice=None):
        if tools and not self.profile.tool_calls:
            raise ValueError("The selected model profile does not enable structured tool calls")
        payload = {
            "model": self.profile.model,
            "messages": messages,
            self.profile.token_parameter: self.profile.max_tokens,
            "stream": False,
        }
        if self.profile.temperature is not None:
            payload["temperature"] = self.profile.temperature
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        started_s, start = time(), monotonic()
        response = _result(run(self._post(payload)))
        if response.tool_calls and not tools:
            raise ValueError("The endpoint returned tool calls when none were requested")
        if self.model_identity and response.model and self.model_identity != response.model:
            raise ValueError("The model endpoint changed identity within the run")
        self.model_identity = response.model or self.model_identity
        self.audit.append(
            {
                "prompt_sha256": fingerprint(messages),
                "usage": response.usage,
                "model": response.model,
                "started_s": started_s,
                "latency_s": monotonic() - start,
            }
        )
        return response

    async def _post(self, payload):
        import httpx

        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        try:
            async with httpx.AsyncClient(
                timeout=self.profile.timeout_s, transport=self.transport, follow_redirects=False
            ) as client:
                task = create_task(client.post(self.profile.endpoint, json=payload, headers=headers))
                try:
                    async with timeout(self.profile.timeout_s):
                        while not task.done():
                            if self.cancelled is not None and self.cancelled():
                                raise RuntimeError("Model request cancelled")
                            await wait((task,), timeout=0.05)
                        response = task.result()
                finally:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except CancelledError:
                            pass
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(f"Model endpoint returned HTTP {response.status_code}")
                return response.json()
        except (TimeoutError, httpx.RequestError) as error:
            raise RuntimeError(f"Model endpoint request failed ({type(error).__name__})") from error

    def preflight(self):
        content = "Reply with OK."
        parameters = {"type": "object", "properties": {}, "additionalProperties": False}
        if self.profile.images:
            from PIL import Image

            data = BytesIO()
            Image.new("RGB", (64, 64), (0, 0, 255)).save(data, format="PNG")
            prompt = "Identify the color of the solid square."
            prompt += (
                " Report the color with the acknowledge function."
                if self.profile.tool_calls
                else " Reply with the single color name."
            )
            content = [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + b64encode(data.getvalue()).decode()},
                },
            ]
            parameters["properties"]["color"] = {"type": "string", "enum": ["red", "green", "blue"]}
            parameters["required"] = ["color"]
        messages = [{"role": "user", "content": content}]
        if self.profile.tool_calls:
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "acknowledge",
                        "description": "Report the requested result of this test",
                        "parameters": parameters,
                    },
                }
            ]
            calls = self.complete(messages, tools=tools, tool_choice="required").tool_calls
            if len(calls) != 1 or calls[0]["function"]["name"] != "acknowledge":
                raise ValueError("The endpoint did not pass structured tool-call preflight")
            arguments = json.loads(calls[0]["function"]["arguments"])
            if arguments != ({"color": "blue"} if self.profile.images else {}):
                raise ValueError("The endpoint returned the wrong structured preflight arguments")
        else:
            reply = self.complete(messages).text
            if self.profile.images and reply.strip(' .\n\t`*"').lower() != "blue":
                raise ValueError("The endpoint did not pass image preflight")
