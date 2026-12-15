"""Public episode view and the authority available to a hosted harness."""

from typing import Any, Protocol, runtime_checkable

from ._record import Record
from .tools import ToolCall, ToolReceipt, ToolSpec, Verification


class CameraFrame(Record):
    rgb: Any
    depth: Any
    intrinsics: Any
    camera_to_world: Any
    freshness: str
    camera: str
    frame: str | None
    timestamp: float | None
    image: Any


class Observation(Record):
    id: str
    instruction: str
    cameras: dict[str, CameraFrame]
    proprio: Any
    robot: Record | None
    focus_camera: str | None
    timestamp: float | None


class RemainingBudget(Record):
    controls: int
    calls: int
    wall_s: float
    risk: float


class EpisodeView(Record):
    observation: Observation
    state: str
    mode: str
    embodiment: Record
    tools: list[ToolSpec]
    history: list[Record]
    budgets: RemainingBudget
    last_receipt: ToolReceipt | None


class TurnResult(Record):
    request: ToolCall
    receipt: ToolReceipt
    view: EpisodeView
    timing: Record


class EpisodeResult(Record):
    episode_id: str
    execution_status: str
    verification: Verification | None
    termination_reason: str
    task_success: bool | None
    score: Record | None
    controls: int
    calls: int


@runtime_checkable
class EpisodePort(Protocol):
    @property
    def finished(self) -> bool: ...

    @property
    def simulation(self) -> bool: ...

    def observe(self) -> dict: ...

    def call(self, tool: str, args: dict, *, observation_id: str) -> dict: ...

    def finish(self) -> dict: ...
