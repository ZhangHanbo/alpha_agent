"""Wire messages for a hosted Rigo vision-language policy."""

from collections.abc import Callable
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from ..core.errors import RigoError


MODEL_SERVICE_VERSION = "rigo.model/v1"
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
MAX_IMAGE_BYTES = 1024 * 1024
MAX_IMAGE_SIDE = 2048
MAX_MODEL_TEXT = 65536

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Version = Literal["rigo.model/v1"]
JsonObject = dict[str, JsonValue]


class InferenceError(RigoError, RuntimeError):
    """The model service is unavailable or did not honor its contract."""


class InferenceTimeout(InferenceError, TimeoutError):
    """A remote inference exchange exceeded its local deadline."""


class InferenceCancelled(InferenceError):
    """The operator or owning run withdrew an inference request."""


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ModelIdentity(Message):
    fingerprint: Digest
    base_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")] | None = None
    base_sha256: Digest | None = None
    checkpoint_sha256: Digest | None = None
    adapter_sha256: Digest | None = None
    policy_interface: Identifier
    runtime: dict[str, str]


class PromptLimits(Message):
    image_history: int = Field(ge=1, le=4)
    camera_limit: int = Field(ge=1, le=8)
    receipt_history: int = Field(ge=1, le=32)


class ModelAvailability(Message):
    model_id: Identifier
    label: str = Field(min_length=1, max_length=120)
    ready: bool
    identity: ModelIdentity | None = None
    prompt_limits: PromptLimits | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def complete_readiness(self) -> Self:
        if self.ready and (self.identity is None or self.prompt_limits is None):
            raise ValueError("A ready model must report its identity and prompt limits")
        return self


class ModelHealth(Message):
    version: Version = MODEL_SERVICE_VERSION
    models: list[ModelAvailability]
    busy: bool = False


class OpenModelSession(Message):
    version: Version = MODEL_SERVICE_VERSION
    episode_id: Identifier
    model_id: Identifier
    fingerprint: Digest
    seed: int = Field(ge=0, lt=2**63)


class ModelSession(Message):
    version: Version = MODEL_SERVICE_VERSION
    session_id: Identifier
    episode_id: Identifier
    model_id: Identifier
    identity: ModelIdentity
    prompt_limits: PromptLimits


class ModelImage(Message):
    camera: Identifier
    frame: str | None = Field(default=None, max_length=128)
    png_b64: str = Field(min_length=1, max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3))


class ModelView(Message):
    id: Identifier
    focus_camera: Identifier | None = None
    cameras: list[ModelImage] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def unique_cameras(self) -> Self:
        if len({image.camera for image in self.cameras}) != len(self.cameras):
            raise ValueError("Duplicate camera in a model view")
        return self


class ModelObservation(ModelView):
    instruction: str = Field(min_length=1, max_length=8192)
    proprio: JsonValue = None
    robot: JsonObject | None = None
    rigo_context: JsonObject | None = None


class ModelHistoryItem(Message):
    observation: ModelView | None = None
    call: JsonObject | None = None
    receipt: JsonObject | None = None


class ModelStepRequest(Message):
    version: Version = MODEL_SERVICE_VERSION
    episode_id: Identifier
    request_id: Identifier
    observation_id: Identifier
    ordinal: int = Field(ge=0)
    observation: ModelObservation
    tools: list[JsonObject] = Field(max_length=128)
    history: list[ModelHistoryItem] = Field(max_length=32)

    @model_validator(mode="after")
    def matches_observation(self) -> Self:
        if self.observation_id != self.observation.id:
            raise ValueError("Observation ID does not match the inference request")
        return self


class ModelProposal(Message):
    tool: Identifier
    args: JsonObject
    intent: JsonObject | None = None
    phase: Literal["preview", "commit"] | None = None
    proposal_id: Identifier | None = None


class ModelStepResponse(Message):
    version: Version = MODEL_SERVICE_VERSION
    episode_id: Identifier
    request_id: Identifier
    observation_id: Identifier
    ordinal: int = Field(ge=0)
    fingerprint: Digest
    decision: Literal["propose", "finish", "escalate", "invalid"]
    proposal: ModelProposal | None = None
    response: str = Field(max_length=MAX_MODEL_TEXT)

    @model_validator(mode="after")
    def matches_decision(self) -> Self:
        if (self.decision == "propose") != (self.proposal is not None):
            raise ValueError("Only a proposed decision can carry a tool call")
        return self


class ModelClient(Protocol):
    def open_session(
        self, request: OpenModelSession, *, deadline: float, cancelled: Callable[[], bool]
    ) -> ModelSession: ...

    def step(
        self, session_id: str, request: ModelStepRequest, *, deadline: float, cancelled: Callable[[], bool]
    ) -> ModelStepResponse: ...

    def close_session(self, session_id: str) -> None: ...
