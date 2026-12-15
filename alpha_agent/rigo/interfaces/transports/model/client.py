"""Bound a local HTTP connection to a versioned model service."""

import asyncio
from collections.abc import Callable
import json
from math import isfinite
from time import monotonic
from typing import TypeVar
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from ....contracts.model_service import (
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    MODEL_SERVICE_VERSION,
    InferenceCancelled,
    InferenceError,
    InferenceTimeout,
    ModelHealth,
    ModelSession,
    ModelStepRequest,
    ModelStepResponse,
    OpenModelSession,
)


T = TypeVar("T", bound=BaseModel)
Cancelled = Callable[[], bool]


class RemoteModelClient:
    def __init__(self, endpoint: str, *, token: str, timeout_s: float = 40) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or not url.port
            or url.username is not None
            or url.password is not None
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise ValueError("The model endpoint must be a loopback HTTP port")
        if not token or not token.isascii() or any(char.isspace() for char in token):
            raise ValueError("The model service token is missing or invalid")
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("The model timeout must be finite and positive")
        self._endpoint = endpoint.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        self._timeout = timeout_s

    async def _exchange(self, method: str, path: str, body: bytes | None, timeout: float) -> bytes:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            async with client.stream(method, self._endpoint + path, headers=self._headers, content=body) as response:
                if not response.is_success:
                    descriptions = {
                        401: "authentication failed",
                        403: "connection refused",
                        404: "model or session unavailable",
                        409: "model busy or request out of sequence",
                        413: "request exceeds the service limit",
                        422: "request did not match the model contract",
                        503: "model service is not ready",
                    }
                    raise InferenceError(f"Remote model {descriptions.get(response.status_code, 'request failed')}")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise InferenceError("Remote model returned an unsupported content encoding")
                result = bytearray()
                async for chunk in response.aiter_raw():
                    if len(result) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise InferenceError("Remote model response exceeds the size limit")
                    result.extend(chunk)
                return bytes(result)

    async def _wait(
        self, method: str, path: str, body: bytes | None, deadline: float, cancelled: Cancelled | None
    ) -> bytes:
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Remote model request cancelled")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise InferenceTimeout("Remote model deadline expired")
        task = asyncio.create_task(self._exchange(method, path, body, remaining))
        try:
            while True:
                if cancelled is not None and cancelled():
                    raise InferenceCancelled("Remote model request cancelled")
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise InferenceTimeout("Remote model deadline expired")
                ready, _ = await asyncio.wait({task}, timeout=min(0.05, remaining))
                if ready:
                    if cancelled is not None and cancelled():
                        raise InferenceCancelled("Remote model request cancelled")
                    if monotonic() >= deadline:
                        raise InferenceTimeout("Remote model deadline expired")
                    return task.result()
        except httpx.TimeoutException as error:
            raise InferenceTimeout("Remote model did not respond before the deadline") from error
        except httpx.HTTPError as error:
            raise InferenceError("Could not reach the remote model service") from error
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _request(
        self,
        method: str,
        path: str,
        reply: type[T] | None,
        *,
        payload: BaseModel | None = None,
        deadline: float | None = None,
        cancelled: Cancelled | None = None,
        timeout: float | None = None,
    ) -> T | None:
        end = monotonic() + (timeout if timeout is not None else self._timeout)
        if deadline is not None:
            end = min(end, deadline)
        body = payload.model_dump_json(exclude_none=True).encode() if payload is not None else None
        if body is not None and len(body) > MAX_REQUEST_BYTES:
            raise InferenceError("Remote model request exceeds the size limit")
        result = asyncio.run(self._wait(method, path, body, end, cancelled))
        if reply is None:
            return None
        try:
            data = json.loads(result)
            if not isinstance(data, dict) or data.get("version") != MODEL_SERVICE_VERSION:
                raise ValueError("Unknown model service version")
            return reply.model_validate(data)
        except (ValueError, ValidationError, UnicodeError, RecursionError) as error:
            raise InferenceError("Remote model returned an invalid response") from error

    def health(self, *, deadline: float | None = None, cancelled: Cancelled | None = None) -> ModelHealth:
        result = self._request("GET", "/healthz", ModelHealth, deadline=deadline, cancelled=cancelled, timeout=5)
        assert result is not None
        return result

    def open_session(
        self, request: OpenModelSession, *, deadline: float | None = None, cancelled: Cancelled | None = None
    ) -> ModelSession:
        result = self._request(
            "POST", "/v1/sessions", ModelSession, payload=request, deadline=deadline, cancelled=cancelled
        )
        assert result is not None
        return result

    def step(
        self,
        session_id: str,
        request: ModelStepRequest,
        *,
        deadline: float | None = None,
        cancelled: Cancelled | None = None,
    ) -> ModelStepResponse:
        path = f"/v1/sessions/{quote(session_id, safe='')}/step"
        result = self._request("POST", path, ModelStepResponse, payload=request, deadline=deadline, cancelled=cancelled)
        assert result is not None
        return result

    def close_session(self, session_id: str) -> None:
        path = f"/v1/sessions/{quote(session_id, safe='')}"
        self._request("DELETE", path, None, timeout=1)
