"""Required and optional backend capabilities bound once per worker or session."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NotRequired, Protocol, TypedDict

from .context import Case, EmbodimentSpec, FaultSpec


class RawObservation(TypedDict):
    instruction: str
    proprio: Any
    cameras: dict[str, dict[str, Any]]
    robot: NotRequired[dict[str, dict[str, Any]]]
    fixtures: NotRequired[dict[str, dict[str, Any]]]
    objects: NotRequired[dict[str, dict[str, Any]]]
    base_pose: NotRequired[dict[str, Any]]


class NativeResult(TypedDict):
    status: str
    controls: int
    reason: NotRequired[str]
    evidence: NotRequired[dict[str, Any]]


class NativeScore(TypedDict):
    success: bool
    terminated: bool
    truncated: bool
    control_steps: NotRequired[int]
    scored: NotRequired[bool]


class Backend(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]: ...
    @property
    def capabilities(self) -> frozenset[str]: ...
    def reset(self, case: Case) -> RawObservation: ...
    def observe(self) -> RawObservation: ...
    def execute(self, name: str, args: dict[str, Any], *, max_controls: int) -> NativeResult: ...
    def score(self) -> NativeScore: ...
    def close(self) -> None: ...


class BoundedExecution(Protocol):
    def execute_bounded(
        self, name: str, args: dict[str, Any], *, max_controls: int, envelope: dict[str, Any], lease: dict[str, Any]
    ) -> NativeResult: ...


class Stoppable(Protocol):
    def stop(self, mode: str) -> dict[str, Any] | None: ...


class MotionPlanning(Protocol):
    def plan_motion(self, name: str, args: dict[str, Any]) -> dict[str, Any] | None: ...


class Described(Protocol):
    embodiment: EmbodimentSpec
    case_identity: dict[str, Any]
    tool_overrides: dict[str, Any]


class FaultInjection(Protocol):
    def inject_fault(self, fault: FaultSpec) -> dict[str, Any]: ...
    def events_since_last_turn(self) -> list[dict[str, Any]]: ...
    def evaluator_label(
        self, call: dict[str, Any], expectation: list[dict[str, Any]], faults: list[dict[str, Any]]
    ) -> dict[str, Any] | None: ...


class EvaluatorTruth(Protocol):
    def evaluator_truth(self) -> dict[str, Any] | None: ...


class OracleSource(Protocol):
    def oracle_act(
        self, observation: dict[str, Any], tools: list[dict[str, Any]], history: list[dict[str, Any]]
    ) -> Any: ...


class RecordingHooks(Protocol):
    def set_recorder(self, callback: Callable[..., None]) -> None: ...
    def set_tick_guard(self, callback: Callable[[], None]) -> None: ...


class StopRequests(Protocol):
    def request_stop(self) -> bool: ...


@dataclass(frozen=True)
class BackendFeatures:
    bounded: bool
    stop: bool
    planner: bool
    faults: bool
    truth: bool
    oracle: bool
    recording: bool
    stop_requests: bool

    @classmethod
    def of(cls, backend: object) -> "BackendFeatures":
        return bind_backend(backend).features


BackendMethod = Callable[..., Any]


@dataclass(frozen=True)
class BackendBinding:
    features: BackendFeatures
    optional: Mapping[str, BackendMethod]
    describe: Callable[[str], Any]

    def case_identity(self) -> dict[str, Any]:
        # The backend assigns reset provenance during reset().
        return self.describe("case_identity") or {}


_METHODS = {
    "bounded": ("execute_bounded",),
    "stop": ("stop",),
    "planner": ("plan_motion",),
    "faults": ("inject_fault", "events_since_last_turn", "evaluator_label", "inject_grasp_miss"),
    "truth": ("evaluator_truth",),
    "oracle": ("oracle_act", "native_oracle"),
    "recording": ("set_recorder", "set_tick_guard"),
    "stop_requests": ("request_stop",),
}


def bind_backend(backend: object) -> BackendBinding:
    operations: dict[str, BackendMethod] = {}
    flags: dict[str, bool] = {}
    reported = getattr(backend, "backend_features", None)
    for feature, names in _METHODS.items():
        methods = {name: method for name in names if callable(method := getattr(backend, name, None))}
        local = bool(methods)
        if reported is not None and not getattr(reported, feature):
            methods = {}
        flags[feature] = local if reported is None else getattr(reported, feature)
        operations.update(methods)
    if callable(segment := getattr(backend, "segment", None)):
        operations["segment"] = segment

    def describe(name: str) -> Any:
        return getattr(backend, name, None)

    return BackendBinding(BackendFeatures(**flags), operations, describe)
