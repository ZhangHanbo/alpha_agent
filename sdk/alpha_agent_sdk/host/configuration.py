"""Portable inputs. Validation and resolution stay in the Rigo application."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class _Section:
    def to_dict(self) -> dict[str, Any]:
        """Emit only supplied options so preset defaults retain their meaning."""
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class EnvironmentConfig(_Section):
    """AlphaGym environment, registered task and native constructor options."""

    env_id: str = "playground.franka"
    task: str = "block_transfer"
    options: dict[str, Any] = field(default_factory=lambda: {"control_mode": "cartesian"})

    def to_dict(self) -> dict[str, Any]:
        return {"env_id": self.env_id, "env_task": self.task, "env_options": asdict(self)["options"]}


@dataclass(frozen=True)
class HarnessConfig(_Section):
    """Reviewed harness and optional frozen preparation artifact."""

    kind: str = "agentic_libero"
    settings: dict[str, Any] = field(default_factory=dict)
    artifact: str | None = None


@dataclass(frozen=True)
class ModelConfig(_Section):
    """Name of a model profile in the machine-local file. Never embed credentials."""

    profile: str = "commercial-vlm"


@dataclass(frozen=True)
class ToolSetConfig(_Section):
    """Overrides replace preset lists. Omit include to retain the preset tools."""

    profile: str = "matched-arm"
    include: list[str] | None = None
    exclude: list[str] | None = None
    sets: list[str] | None = None
    providers: dict[str, dict] | None = None
    bindings: dict[str, Any] | None = None
    disable_providers: list[str] | None = None
    dependencies: dict[str, list[str]] | None = None


@dataclass(frozen=True)
class Budget(_Section):
    """Limits per episode. Controls are native steps and wall time is seconds."""

    max_calls: int = 64
    max_controls: int = 1600
    max_controls_per_call: int = 400
    max_wall_s: float = 900
    mode: str = "bounded_auto"
    risk_budget: float | None = None


@dataclass(frozen=True)
class RunConfig(_Section):
    """A portable simulation run. Use to_dict() for the CLI-compatible wire format."""

    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    harness: HarnessConfig = field(default_factory=HarnessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tools: ToolSetConfig = field(default_factory=ToolSetConfig)
    budget: Budget = field(default_factory=Budget)
    recording: str = "turns"

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "alphagym",
            "simulator": self.environment.to_dict(),
            "harness": self.harness.to_dict(),
            "model": self.model.to_dict(),
            "tools": self.tools.to_dict(),
            "runtime": self.budget.to_dict(),
            "recording": self.recording,
        }
