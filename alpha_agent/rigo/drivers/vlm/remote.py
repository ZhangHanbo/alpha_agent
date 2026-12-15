"""Use a remote model for proposals while the local session owns execution."""

from base64 import b64decode, b64encode
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from io import BytesIO
from time import monotonic
from typing import Any, cast

import numpy as np
from PIL import Image
from pydantic import JsonValue

from ...contracts.driver import DriverStep
from ...contracts.model_service import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_SIDE,
    InferenceCancelled,
    InferenceError,
    InferenceTimeout,
    JsonObject,
    ModelClient,
    ModelHistoryItem,
    ModelImage,
    ModelObservation,
    ModelSession,
    ModelStepRequest,
    ModelView,
    OpenModelSession,
    PromptLimits,
)
from ...core.images import rgb_image
from ...recording.bundle import public_value


def _public_object(value: Mapping[str, Any]) -> JsonObject:
    return cast(JsonObject, public_value(value))


def _optional_object(value: object) -> JsonObject | None:
    return _public_object(value) if isinstance(value, Mapping) else None


def _frame(name: str, camera: dict) -> ModelImage:
    image = rgb_image(camera["rgb"])
    if max(image.size) > MAX_IMAGE_SIDE:
        raise InferenceError("Model input exceeds the camera resolution limit")
    stream = BytesIO()
    image.save(stream, format="PNG")
    if stream.getbuffer().nbytes > MAX_IMAGE_BYTES:
        raise InferenceError("Model input exceeds the encoded camera size limit")
    return ModelImage(camera=name, frame=camera.get("frame"), png_b64=b64encode(stream.getvalue()).decode("ascii"))


def _view(observation: dict, limit: int) -> ModelView:
    cameras = observation.get("cameras", {})
    ordered = list(cameras)
    focus = observation.get("focus_camera")
    if focus in cameras:
        ordered.remove(focus)
        ordered.insert(0, focus)
    return ModelView(
        id=observation["id"],
        focus_camera=focus,
        cameras=[_frame(name, cameras[name]) for name in ordered[:limit]],
    )


def _recent_history(history: Sequence[dict], limits: PromptLimits) -> list[ModelHistoryItem]:
    recent = history[-max(limits.receipt_history, limits.image_history - 1) :]
    framed = [idx for idx, item in enumerate(recent) if item.get("observation")]
    keep_images = set(framed[-(limits.image_history - 1) :]) if limits.image_history > 1 else set()
    return [
        ModelHistoryItem(
            observation=_view(item["observation"], limits.camera_limit) if index in keep_images else None,
            call=_optional_object(item.get("call")),
            receipt=_optional_object(item.get("receipt")),
        )
        for index, item in enumerate(recent)
    ]


def _decode_view(view: ModelView) -> dict:
    cameras = {}
    for camera in view.cameras:
        raw = b64decode(camera.png_b64, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Encoded model image exceeds its size limit")
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.mode != "RGB" or max(image.size) > MAX_IMAGE_SIDE or getattr(image, "is_animated", False):
                raise ValueError("Model images require bounded, static RGB PNG frames")
            cameras[camera.camera] = {"rgb": np.array(image), "frame": camera.frame}
    return {"id": view.id, "focus_camera": view.focus_camera, "cameras": cameras}


def decode_model_input(request: ModelStepRequest, limits: PromptLimits) -> tuple[dict, list[dict], list[dict]]:
    """Decode only the model-facing projection of the public episode context."""
    views = [turn.observation for turn in request.history if turn.observation is not None] + [request.observation]
    if len(views) > limits.image_history or any(len(view.cameras) > limits.camera_limit for view in views):
        raise ValueError("Model image history exceeds the checkpoint limits")
    if len(request.history) > max(limits.receipt_history, limits.image_history - 1):
        raise ValueError("Model receipt history exceeds the checkpoint limits")
    observation = {
        **_decode_view(request.observation),
        **_public_object(request.observation.model_dump(exclude={"id", "focus_camera", "cameras"})),
    }
    history = [
        {
            "call": _optional_object(turn.call),
            "receipt": _optional_object(turn.receipt),
            **({"observation": _decode_view(turn.observation)} if turn.observation is not None else {}),
        }
        for turn in request.history
    ]
    return observation, [_public_object(tool) for tool in request.tools], history


class RemoteDriver:
    request_prefix = "remote"
    end_reason = "call_budget"
    records_agent_events = True

    def __init__(
        self,
        client: ModelClient,
        model_id: str,
        expected_fingerprint: str,
        *,
        episode_id: str,
        deadline: Callable[[], float],
        cancelled: Callable[[], bool],
        record: Callable[[dict], None],
    ) -> None:
        self.client = client
        self.model_id = model_id
        self.expected_fingerprint = expected_fingerprint
        self.episode_id = episode_id
        self.deadline = deadline
        self.cancelled = cancelled
        self.record = record
        self.session: ModelSession | None = None

    def _verify_active(self) -> None:
        if self.cancelled():
            raise InferenceCancelled("Remote model request cancelled")
        if monotonic() >= self.deadline():
            raise InferenceTimeout("Remote model deadline expired")

    def reset(self, seed: int) -> None:
        self.close()
        self._verify_active()
        self.session = self.client.open_session(
            OpenModelSession(
                episode_id=self.episode_id,
                model_id=self.model_id,
                fingerprint=self.expected_fingerprint,
                seed=seed,
            ),
            deadline=self.deadline(),
            cancelled=self.cancelled,
        )
        if (self.session.model_id, self.session.episode_id, self.session.identity.fingerprint) != (
            self.model_id,
            self.episode_id,
            self.expected_fingerprint,
        ):
            self.close()
            raise InferenceError("Remote model session identity changed")

    def close(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            with suppress(InferenceError, OSError):
                self.client.close_session(session.session_id)

    def turn_limit(self, budget: int) -> int:
        return budget

    def act_turn(self, context: dict, history: Sequence[dict], *, request_id: str, ordinal: int) -> DriverStep:
        self._verify_active()
        session = self.session
        if session is None:
            raise InferenceError("Remote model session was not opened")
        observation = context["observation"]
        view = _view(observation, session.prompt_limits.camera_limit)
        request = ModelStepRequest(
            episode_id=self.episode_id,
            request_id=request_id,
            observation_id=view.id,
            ordinal=ordinal,
            observation=ModelObservation(
                id=view.id,
                focus_camera=view.focus_camera,
                cameras=view.cameras,
                instruction=observation["instruction"],
                proprio=cast(JsonValue, public_value(observation.get("proprio"))),
                robot=_optional_object(observation.get("robot")),
                rigo_context=_optional_object(observation.get("rigo_context")),
            ),
            tools=[_public_object(tool) for tool in context["tools"]],
            history=_recent_history(history, session.prompt_limits),
        )
        started = monotonic()
        reply = self.client.step(session.session_id, request, deadline=self.deadline(), cancelled=self.cancelled)
        self._verify_active()
        if (reply.episode_id, reply.request_id, reply.observation_id, reply.ordinal, reply.fingerprint) != (
            self.episode_id,
            request_id,
            view.id,
            ordinal,
            self.expected_fingerprint,
        ):
            raise InferenceError("Remote model response does not match the pending turn")
        self.record({**reply.model_dump(mode="json", exclude_none=True), "latency_s": monotonic() - started})
        if reply.proposal is not None:
            return DriverStep(reply.proposal.model_dump(exclude_none=True))
        if reply.decision == "invalid":
            return DriverStep({"tool": "invalid_model_call", "args": {}})
        return DriverStep(None, escalate=reply.decision == "escalate")
