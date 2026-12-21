"""Portable simulation contract. Only the host can initialize and score a trial."""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol, runtime_checkable

from ._record import Record
from .harness import DevelopmentPort
from .model import ModelPort
from .tools import ToolPort
from .v2 import Artifact, ExperienceSnapshot, HarnessResult

HARNESS_V3 = "rigo.harness/v3"


@dataclass(frozen=True, slots=True)
class HarnessSpecV3:
    """Installed method identity, capabilities and algorithm-specific settings."""

    name: str
    version: str
    implementation: str = "python"
    label: str = ""
    supported_environments: tuple[str, ...] = ()
    settings_schema: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    default_settings: dict = field(default_factory=dict)
    default_debug_trials: int = 0
    supports_continual_learning: bool = False
    experience_format: str = "cap-artifacts"
    requires_artifact: bool = False
    requires_images: bool = False
    supports_recovery: bool = False
    supports_debugging: bool = False
    default_test_trials: int = 5
    requires_model: bool = False
    required_tools: tuple[str, ...] = ()
    requires_tool_calls: bool = False
    requires_program: bool = False
    supports_step: bool = False
    # Layout constraints are independent of the format used to read experience.
    layout_protocol: str | None = None

    def require_tools(self, names: Iterable[str]) -> None:
        """Check the final, authorized tool set before opening a simulator."""
        if missing := set(self.required_tools) - set(names):
            raise ValueError(f"Missing required tools for {self.name}: {sorted(missing)}")


@runtime_checkable
class TrialPort(Protocol):
    """Capabilities valid for one continuous scene. No reset or hidden judge."""

    @property
    def remaining_budget(self) -> dict: ...

    @property
    def simulation(self) -> bool: ...

    @property
    def finished(self) -> bool: ...

    def observe(self) -> dict: ...

    def call(self, tool: str, args: dict, *, observation_id: str, request_id: str | None = None) -> dict: ...

    def run_policy(self, artifact: Artifact, *, request_id: str | None = None) -> dict: ...

    def recovery(self, *, cause: str, goal: str) -> AbstractContextManager: ...

    def finish(self) -> dict: ...


class TaskPort(Protocol):
    """A method may request only pre-authorized debug layouts."""

    @property
    def remaining(self) -> int: ...

    @property
    def initializations(self) -> int: ...

    def apply_experience(self, trial_id: str) -> dict:
        """Apply the approved update from a successful debug trial to this task's private snapshot."""
        ...

    def run_debug_trial(
        self,
        callback: Callable[[TrialPort], HarnessResult],
        *,
        initialization: Literal["next", "repeat"] | int = "next",
        verify: bool = False,
        request_id: str | None = None,
    ) -> dict: ...


@runtime_checkable
class HarnessV3(Protocol):
    """Required entry points. Preparation and task debugging are optional."""

    def describe(self) -> HarnessSpecV3: ...

    def run_trial(
        self,
        trial: TrialPort,
        model: ModelPort,
        tools: ToolPort,
        *,
        artifact: Artifact | None,
        experience: ExperienceSnapshot,
        settings: dict,
    ) -> HarnessResult: ...


class PreparingHarnessV3(HarnessV3, Protocol):
    def prepare(
        self,
        development: DevelopmentPort,
        model: ModelPort,
        tools: ToolPort,
        *,
        experience: ExperienceSnapshot,
        settings: dict,
    ) -> Artifact | None: ...


class DebuggingHarnessV3(HarnessV3, Protocol):
    def debug_task(
        self,
        task: TaskPort,
        model: ModelPort,
        tools: ToolPort,
        *,
        experience: ExperienceSnapshot,
        settings: dict,
    ) -> Artifact | None: ...


@dataclass(frozen=True, slots=True)
class ExperimentConfigV3:
    """Unresolved JSON inputs. Missing settings and budgets inherit the registered method's defaults."""

    harness: dict
    tasks: list[dict]
    contract: str = HARNESS_V3
    model: str | None = None
    tools: str | None = None
    experience: str | None = None
    evaluation: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    id: str | None = None
    backend: Literal["native", "studio", "cap"] | None = None
    studio_url: str | None = None
    library_digest: str | None = None
    artifact: str | None = None

    @staticmethod
    def schema(spec: HarnessSpecV3 | None = None) -> dict:
        """Draft 2020-12 request schema. A selected method supplies its private controls."""
        name = {"type": "string", "pattern": r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,159}$"}
        text = {"type": "string", "minLength": 1}
        natural = {"type": "integer", "minimum": 0}
        positive = {"type": "integer", "minimum": 1}
        seconds = {"type": "number", "exclusiveMinimum": 0}

        def obj(properties, *required):
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": list(required),
            }

        task = obj(
            {
                "environment": {**name, "not": {"pattern": r"^real(?:\.|$)"}},
                "task": text,
                "partition": text,
                "init_mode": text,
                "artifact": name,
                "cases": {"type": "array", "items": {"type": "object"}},
                "env_options": {"type": "object"},
                **{
                    f"{role}_{key}": {"type": "array", "items": element, "uniqueItems": role == "test"}
                    for key, element in (("case_ids", text), ("seeds", natural))
                    for role in ("debug", "test")
                },
            },
            "environment",
            "task",
        )
        task["allOf"] = [{"not": {"required": [f"{role}_case_ids", f"{role}_seeds"]}} for role in ("debug", "test")]
        evaluation = obj(
            {
                "max_debug_trials": {**natural, **({"default": spec.default_debug_trials} if spec else {})},
                "num_test_trials": {**positive, **({"default": spec.default_test_trials} if spec else {})},
                "profile": {"enum": ["method_default", "direct", "budget_matched"], "default": "method_default"},
                "budgets": {"type": "array", "items": natural, "minItems": 1, "uniqueItems": True},
                "continual": {"type": "boolean", "default": False},
                "sequential": {"type": "boolean", "default": False},
            }
        )
        limits = obj(
            {
                "max_wall_s": {**seconds, "default": 900},
                "max_controls": {**positive, "default": 1000},
                "max_calls": {**positive, "default": 64},
                "max_task_wall_s": seconds,
                "max_task_controls": positive,
                "max_task_model_calls": natural,
            }
        )
        harness = obj(
            {
                "name": {"const": spec.name} if spec else name,
                "settings": (
                    {**deepcopy(spec.settings_schema), "default": deepcopy(spec.default_settings)}
                    if spec
                    else {"type": "object"}
                ),
            },
            "name",
        )
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            **obj(
                {
                    "contract": {"const": HARNESS_V3},
                    "harness": harness,
                    "evaluation": evaluation,
                    "limits": limits,
                    "tasks": {"type": "array", "items": task, "minItems": 1},
                    "backend": {"enum": ["native", "studio", "cap"]},
                    "studio_url": text,
                    **{key: name for key in ("id", "model", "tools", "experience", "artifact", "library_digest")},
                },
                "contract",
                "harness",
                "tasks",
            ),
        }

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


class TrialResultV3(Record):
    """One independently scored initialization, including failures and interruptions."""

    id: str
    role: Literal["debug", "test"]
    seed: int | None
    task_success: bool | None
    program_ok: bool | None
    quality: str
    controls: int
    online_s: float
    recoveries: list[Record] | None


class TaskResultV3(Record):
    id: str
    task: str
    status: str
    trials: list[TrialResultV3]
    summary: Record


class ExperimentReportV3(Record):
    """Typed mapping with forward-compatible host evidence and nullable metrics."""

    id: str
    contract: str
    status: str
    summary: Record
    tasks: list[TaskResultV3]
    branches: Record
    output: str
