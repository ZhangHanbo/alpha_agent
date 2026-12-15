"""Versioned configuration with lossless serialization of supplied values."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal
from warnings import warn

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictBool, StrictFloat, StrictInt, ValidationError

from ..core.errors import ConfigError
from .types import AutonomyMode


BackendName = Literal["alphagym", "libero", "robocasa", "behavior"]
RecordingLevel = Literal["turns", "video", "full", "off"]
# JSON integers and floats are both legal, and their representations affect provenance digests.
Number = StrictInt | StrictFloat


class Section(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class SimulatorConfig(Section):
    source_root: Path | None = None
    runtime_python: Path | None = None
    source_commit: str | None = None
    allow_dirty: StrictBool = False
    task: str | None = None
    env_id: str | None = None
    env_task: str | None = None
    env_options: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    worker_timeout: Number = Field(default=300, gt=0)


class RuntimeConfig(Section):
    # Runtime keys are forwarded as keyword arguments to EpisodeSession.
    model_config = ConfigDict(extra="forbid")

    max_calls: int = Field(default=64, gt=0, strict=True)
    max_controls: int = Field(default=1600, gt=0, strict=True)
    max_controls_per_call: int = Field(default=400, gt=0, strict=True)
    max_wall_s: Number = Field(default=900, gt=0)
    risk_budget: Number = Field(default=1.0, ge=0)
    mode: AutonomyMode | None = None
    ceiling: AutonomyMode | None = None
    simulation: StrictBool = True
    safety: dict[str, Any] | None = None
    allow_irreversible: StrictBool = False


class PolicyConfig(Section):
    kind: Literal["hold", "scripted", "oracle", "model", "remote_model", "plugin"] = "hold"
    profile: str | None = Field(default=None, min_length=1)


class ToolsConfig(Section):
    profile: str = "manipulation"
    sets: list[str] = Field(default_factory=list)
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    providers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    bindings: dict[str, Any] = Field(default_factory=dict)
    disable_providers: list[str] = Field(default_factory=list)
    dependencies: dict[str, list[str]] = Field(default_factory=dict)


class RecordingConfig(Section):
    level: RecordingLevel = "video"
    fps: Number = Field(default=10, gt=0)


class RigoConfig(Section):
    config_version: Literal[1] = 1
    backend: BackendName
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    tools: ToolsConfig | str = "manipulation"
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    recording: RecordingConfig | RecordingLevel = "video"
    step_mode: StrictBool = False
    reliability: dict[str, Path] = Field(default_factory=dict)
    fault_matrix: StrictBool | dict[str, Any] | None = None
    cases: list[dict[str, Any]] | None = None
    evaluation: dict[str, Any] | None = None
    harness: dict[str, Any] | None = None
    model: dict[str, Any] | None = None
    teacher: dict[str, Any] | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)
    _wire: dict[str, Any] | None = PrivateAttr(default=None)

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "RigoConfig":
        try:
            parsed = cls.model_validate(value)
        except ValidationError as error:
            raise ConfigError(f"Invalid Rigo config: {error}") from error
        # Preserve omission and numeric representation in historical provenance.
        parsed._wire = deepcopy(value)
        sections = (
            ("config", parsed),
            ("runtime", parsed.runtime),
            ("tools", parsed.tools),
            ("recording", parsed.recording),
        )
        for name, section in sections:
            if isinstance(section, BaseModel) and section.model_extra:
                fields = ", ".join(sorted(section.model_extra))
                warn(f"Unknown Rigo {name} fields: {fields}", UserWarning, stacklevel=2)
        return parsed

    def to_dict(self) -> dict[str, Any]:
        """Return a lossless copy of the original mapping for historical provenance."""
        return deepcopy(self._wire) if self._wire is not None else self.execution_dict()

    def execution_dict(self) -> dict[str, Any]:
        """Export validated settings for execution, preserving omitted fields."""
        return self.model_dump(mode="json", exclude_unset=True)


def from_legacy(mapping: dict[str, Any]) -> RigoConfig:
    warn("The Rigo 'suite' configuration dialect is deprecated", DeprecationWarning, stacklevel=2)
    config = deepcopy(mapping)
    config["backend"] = config.pop("suite", None)
    runtime = config.setdefault("runtime", {})
    if "safety" in config:
        runtime.setdefault("safety", config.pop("safety"))
    return RigoConfig.from_mapping(config)
