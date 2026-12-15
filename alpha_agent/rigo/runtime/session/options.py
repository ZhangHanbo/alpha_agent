"""Options at the verified episode boundary."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from math import isfinite
from typing import Any, TypeVar

from ...contracts import AutonomyMode
from ..verify import PreActionVerifier
from ..verify.workspace import SafetyPolicy


PROMPT_VERSION = "rigo.agent-context/v1"
DEFAULT_PROMPT_DIGEST = "bf4e71f0646db627d6f1369981441175901848202a2a1324ae3e358424b81459"


@dataclass(frozen=True)
class SessionLimits:
    max_calls: int = 64
    max_controls: int = 1600
    max_controls_per_call: int = 400
    max_wall_s: float = 900
    risk_budget: float = 1.0

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (self.max_calls, self.max_controls, self.max_controls_per_call)
        ):
            raise ValueError("Call and control budgets must be positive integers")
        if (
            not isfinite(self.max_wall_s)
            or self.max_wall_s <= 0
            or not isfinite(self.risk_budget)
            or self.risk_budget < 0
        ):
            raise ValueError("Invalid wall-clock or risk budget")


@dataclass(frozen=True)
class SessionPolicy:
    mode: AutonomyMode | str = AutonomyMode.BOUNDED_AUTO
    ceiling: AutonomyMode | str = AutonomyMode.BOUNDED_AUTO
    simulation: bool = True
    allow_irreversible: bool = False
    safety: SafetyPolicy | dict[str, Any] | None = None


@dataclass(frozen=True)
class SessionHooks:
    event_sink: Callable[..., Any] | None = None
    event_clock: Callable[[], dict[str, Any]] | None = None
    agent_sink: Callable[..., Any] | None = None
    approver: Callable[..., Any] | None = None
    step_approver: Callable[..., Any] | None = None


@dataclass(frozen=True)
class SessionServices:
    segmenter: Callable[..., Any] | None = None
    verifier: PreActionVerifier | None = None
    annex: Any = None
    reliability: dict[str, Any] | None = None
    prompt_sha256: str = DEFAULT_PROMPT_DIGEST


Section = TypeVar("Section", SessionLimits, SessionPolicy, SessionHooks, SessionServices)


def section(cls: type[Section], supplied: Section | None, legacy: dict[str, Any]) -> Section:
    values = {field.name: legacy.pop(field.name) for field in fields(cls) if field.name in legacy}
    if supplied is not None and values:
        raise TypeError(f"{cls.__name__} cannot be combined with legacy options: {', '.join(values)}")
    return supplied if supplied is not None else cls(**values)
