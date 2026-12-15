"""Host immutable Rigo model checkpoints behind a bounded loopback API."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import gc
from hmac import compare_digest
import json
import logging
from pathlib import Path
from time import monotonic
from typing import Annotated, Any, Literal, TypeVar
from uuid import uuid4

from PIL import Image
from pydantic import Field, StringConstraints, ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ....contracts.model_service import (
    MAX_MODEL_TEXT,
    MAX_REQUEST_BYTES,
    MODEL_SERVICE_VERSION,
    Digest,
    Identifier,
    Message,
    ModelAvailability,
    ModelHealth,
    ModelProposal,
    ModelSession,
    ModelStepRequest,
    ModelStepResponse,
    OpenModelSession,
)
from ....core.jsonio import read_json
from ....drivers.vlm.checkpoint import ModelDescriptor, ServedModel, describe_served_model, load_served_model
from ....drivers.vlm.remote import decode_model_input


LOG = logging.getLogger(__name__)
ResponseModel = TypeVar("ResponseModel", bound=Message)
Loader = Callable[[dict, Path | None, str | None], ServedModel]
Describe = Callable[[dict, Path | None, str | None], ModelDescriptor]


class ServedModelConfig(Message):
    label: str = Field(min_length=1, max_length=120)
    model: dict[str, Any]
    checkpoint: Path | None = None
    base_sha256: Digest | None = None


class ModelServerConfig(Message):
    port: int = Field(default=8780, ge=1, le=65535)
    token_env: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")] = "RIGO_MODEL_TOKEN"
    inference_timeout_s: float = Field(default=40, gt=0, le=600)
    session_ttl_s: float = Field(default=900, gt=0, le=7200)
    max_sessions: Literal[1] = 1
    models: dict[Identifier, ServedModelConfig] = Field(min_length=1, max_length=8)


def load_model_server_config(path: Path) -> ModelServerConfig:
    path = path.expanduser().resolve()
    config = ModelServerConfig.model_validate_json(json.dumps(read_json(path)))
    for spec in config.models.values():
        if spec.checkpoint is not None:
            spec.checkpoint = (path.parent / spec.checkpoint.expanduser()).resolve()
        source = spec.model.get("source")
        if isinstance(source, str):
            local = path.parent / Path(source).expanduser()
            if source.startswith((".", "~", "/")) or local.exists():
                if not local.is_dir():
                    raise ValueError("The configured model source directory does not exist")
                spec.model["source"] = str(local.resolve())
    return config


@dataclass
class _Session:
    response: ModelSession
    actor: Any
    expires: float
    ordinal: int = 0
    requests: set[str] = field(default_factory=set)
    active: bool = False


async def _body(request: Request, schema: type[ResponseModel]) -> ResponseModel:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Model request exceeds the size limit")
        data.extend(chunk)
    try:
        value = json.loads(data)
        if not isinstance(value, dict) or value.get("version") != MODEL_SERVICE_VERSION:
            raise ValueError("Unknown model service version")
        return schema.model_validate(value)
    except (ValueError, ValidationError, UnicodeError, RecursionError) as error:
        raise HTTPException(422, "Invalid model request") from error


def _model_response(session: ModelSession, request: ModelStepRequest, call, response: str) -> ModelStepResponse:
    proposal = None
    if call is None:
        decision = "finish"
    elif call == {"escalate": True}:
        decision = "escalate"
    elif isinstance(call, dict):
        try:
            proposal = ModelProposal.model_validate({key: value for key, value in call.items() if key != "id"})
        except ValidationError:
            decision = "invalid"
        else:
            decision = "propose"
    else:
        decision = "invalid"
    return ModelStepResponse(
        episode_id=request.episode_id,
        request_id=request.request_id,
        observation_id=request.observation_id,
        ordinal=request.ordinal,
        fingerprint=session.identity.fingerprint,
        decision=decision,
        proposal=proposal,
        response=response[:MAX_MODEL_TEXT],
    )


def _json(model: Message, status: int = 200) -> JSONResponse:
    return JSONResponse(model.model_dump(mode="json", exclude_none=True), status_code=status)


class _ModelService:
    def __init__(self, config: ModelServerConfig, token: str, loader: Loader, describe: Describe):
        if not token or not token.isascii() or any(char.isspace() for char in token):
            raise ValueError("The model service token is missing or invalid")
        self.config = config
        self._authorization = f"Bearer {token}".encode()
        self.loader = loader
        self.describe = describe
        self.descriptors: dict[str, ModelDescriptor] = {}
        self.resident: ServedModel | None = None
        self.opening = False
        self.sessions: dict[str, _Session] = {}
        self.gpu = asyncio.Lock()

    def _authorize(self, request: Request) -> None:
        if request.url.hostname != "127.0.0.1" or request.headers.get("origin") is not None:
            raise HTTPException(403, "Model service requires a loopback client")
        if not compare_digest(request.headers.get("authorization", "").encode(), self._authorization):
            raise HTTPException(401, "Model service authentication required")

    @asynccontextmanager
    async def lifespan(self, _app):
        for name, spec in self.config.models.items():
            try:
                self.descriptors[name] = await asyncio.to_thread(
                    self.describe, spec.model, spec.checkpoint, spec.base_sha256
                )
            except Exception:
                LOG.exception("Configured model %s failed its readiness check", name)
        try:
            yield
        finally:
            self.sessions.clear()
            self.resident = None

    def _busy(self) -> bool:
        return self.opening or self.gpu.locked() or len(self.sessions) >= self.config.max_sessions

    def _conflicting_model(self, descriptor: ModelDescriptor) -> bool:
        return bool(self.sessions) and self.resident is not None and self.resident.identity != descriptor.identity

    async def health(self, request: Request) -> JSONResponse:
        self._authorize(request)
        self._reap()
        models = []
        for model_id, spec in self.config.models.items():
            descriptor = self.descriptors.get(model_id)
            reason = None
            if descriptor is None:
                reason = "Configured model failed its readiness check. Check the model service logs."
            elif self._conflicting_model(descriptor):
                reason = "A different model has an active session"
            models.append(
                ModelAvailability(
                    model_id=model_id,
                    label=spec.label,
                    ready=reason is None,
                    identity=descriptor.identity if descriptor else None,
                    prompt_limits=descriptor.prompt_limits if descriptor else None,
                    reason=reason,
                )
            )
        return _json(ModelHealth(models=models, busy=self._busy()))

    def _reap(self) -> None:
        now = monotonic()
        for session_id, session in tuple(self.sessions.items()):
            if session.expires <= now and not session.active:
                del self.sessions[session_id]

    async def _load_resident(self, model_id: str, descriptor: ModelDescriptor) -> ServedModel:
        if self.resident is not None and self.resident.identity == descriptor.identity:
            return self.resident
        self.resident = None
        spec = self.config.models[model_id]

        def load():
            gc.collect()
            return self.loader(spec.model, spec.checkpoint, spec.base_sha256)

        pending = asyncio.create_task(asyncio.to_thread(load))
        try:
            model = await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Preserve the reservation until the off-thread model load releases its resources.
            await asyncio.gather(pending, return_exceptions=True)
            raise
        except Exception as error:
            LOG.exception("Configured model %s could not be loaded", model_id)
            raise HTTPException(503, "Could not load the configured model") from error
        if model.identity != descriptor.identity or model.prompt_limits != descriptor.prompt_limits:
            raise HTTPException(409, "Model evidence changed during startup")
        self.resident = model
        return model

    async def open_session(self, request: Request) -> JSONResponse:
        self._authorize(request)
        value = await _body(request, OpenModelSession)
        self._reap()
        descriptor = self.descriptors.get(value.model_id)
        if descriptor is None:
            raise HTTPException(503, "Configured model is unavailable")
        if descriptor.identity.fingerprint != value.fingerprint:
            raise HTTPException(409, "Model identity changed")
        if self._busy() or self._conflicting_model(descriptor):
            raise HTTPException(409, "Model service is busy")
        self.opening = True
        try:
            model = await self._load_resident(value.model_id, descriptor)
            if await request.is_disconnected():
                return JSONResponse({"error": "Model session startup was cancelled"}, status_code=499)
            # Only the per-episode RNG is initialized here. The model and processor are reused.
            actor = model.new_episode(value.seed)
            response = ModelSession(
                session_id=uuid4().hex,
                episode_id=value.episode_id,
                model_id=value.model_id,
                identity=model.identity,
                prompt_limits=model.prompt_limits,
            )
            self.sessions[response.session_id] = _Session(response, actor, monotonic() + self.config.session_ttl_s)
            return _json(response, 201)
        finally:
            self.opening = False

    async def close_session(self, request: Request) -> Response:
        self._authorize(request)
        self.sessions.pop(request.path_params["session_id"], None)
        return Response(status_code=204)

    async def _propose(self, session: _Session, value: ModelStepRequest) -> ModelStepResponse:
        try:
            observation, tools, history = await asyncio.to_thread(
                decode_model_input, value, session.response.prompt_limits
            )
        except (ValueError, OSError, MemoryError, Image.DecompressionBombError) as error:
            raise HTTPException(422, "Invalid model input") from error
        started = monotonic()
        inference = asyncio.create_task(
            asyncio.to_thread(
                session.actor.propose,
                observation,
                tools,
                history,
                timeout_s=self.config.inference_timeout_s,
            )
        )
        try:
            call, response = await asyncio.shield(inference)
        except asyncio.CancelledError:
            # Finish the outstanding off-thread call before allowing another policy to use the GPU.
            await asyncio.gather(inference, return_exceptions=True)
            raise
        except Exception as error:
            LOG.exception("Configured model inference failed")
            raise HTTPException(503, "Remote inference failed") from error
        if monotonic() - started >= self.config.inference_timeout_s:
            raise HTTPException(503, "Remote inference exceeded its deadline")
        return _model_response(session.response, value, call, response)

    async def step(self, request: Request) -> JSONResponse:
        self._authorize(request)
        value = await _body(request, ModelStepRequest)
        self._reap()
        session_id = request.path_params["session_id"]
        session = self.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Model session is closed or expired")
        if (
            session.response.episode_id != value.episode_id
            or session.ordinal != value.ordinal
            or value.request_id in session.requests
            or self.opening
            or self.gpu.locked()
        ):
            raise HTTPException(409, "Model session is busy or the request is out of sequence")
        async with self.gpu:
            session.active = True
            try:
                result = await self._propose(session, value)
                if self.sessions.get(session_id) is not session:
                    raise HTTPException(404, "Model session was closed")
                session.ordinal += 1
                session.requests.add(value.request_id)
                return _json(result)
            except BaseException:
                self.sessions.pop(session_id, None)
                raise
            finally:
                session.active = False
                session.expires = monotonic() + self.config.session_ttl_s


def create_model_app(
    config: ModelServerConfig,
    *,
    token: str,
    loader: Loader = load_served_model,
    describe: Describe = describe_served_model,
) -> Starlette:
    service = _ModelService(config, token, loader, describe)
    return Starlette(
        routes=[
            Route("/healthz", service.health),
            Route("/v1/sessions", service.open_session, methods=["POST"]),
            Route("/v1/sessions/{session_id}/step", service.step, methods=["POST"]),
            Route("/v1/sessions/{session_id}", service.close_session, methods=["DELETE"]),
        ],
        lifespan=service.lifespan,
    )
