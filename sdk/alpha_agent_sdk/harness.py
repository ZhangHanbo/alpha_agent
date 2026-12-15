"""Authoring API for trusted in-process harnesses."""

from collections.abc import Callable

from ._registration import checked_harness
from .contracts import DevelopmentPort, ModelPort, ToolPort
from .contracts.v2 import (
    HARNESS_V2,
    Artifact,
    EpisodePortV2,
    ExperienceSnapshot,
    HarnessResult,
    HarnessSpec,
    HarnessV2,
    PreparingHarnessV2,
)

__all__ = [
    "HARNESS_V2",
    "Artifact",
    "DevelopmentPort",
    "EpisodePortV2",
    "ExperienceSnapshot",
    "HarnessResult",
    "HarnessSpec",
    "HarnessV2",
    "ModelPort",
    "PreparingHarnessV2",
    "ToolPort",
]


class HarnessRegistry:
    """Explicit trusted factories. Each evaluation episode receives a fresh instance."""

    def __init__(self, *, reserved: Callable[[str], bool] | None = None):
        self._reserved = reserved
        self._factories = {}

    def register(self, factory):
        _, spec = checked_harness(factory)
        if self._reserved and self._reserved(spec.name):
            raise ValueError("Cannot replace a built-in v2 harness")
        if spec.name in self._factories:
            raise ValueError("Harness already registered")
        self._factories[spec.name] = lambda: checked_harness(factory, spec)[0]
        return spec

    def factory(self, name: str):
        """Resolve a registered v2 factory. Its identity is checked at every instantiation."""
        return self._factories[name]

    def __contains__(self, name: str):
        return name in self._factories

    def develop(self, name: str, config: dict, **bindings) -> dict:
        """Prepare a registered method. Pass this result as prepared= to evaluate()."""
        from alpha_agent.rigo.evaluation import run_development

        return run_development(
            {"episode_role": "task_debugging", **config}, harness_factory=self._factories[name], **bindings
        )

    def evaluate(self, name: str, config: dict, **bindings) -> dict:
        """Run a trusted registration with caller-supplied, host-owned backend and model factories."""
        from alpha_agent.rigo.evaluation import run_experiment

        return run_experiment(config, harness_factory=self._factories[name], **bindings)


__all__.append("HarnessRegistry")
