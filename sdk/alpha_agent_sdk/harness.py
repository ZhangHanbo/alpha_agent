"""Authoring API for trusted in-process harnesses."""

from collections.abc import Callable

from ._registration import checked_harness
from .contracts import DevelopmentPort, ModelPort, ToolPort
from .contracts.v3 import (
    HARNESS_V3,
    HarnessSpecV3,
    HarnessV3,
    PreparingHarnessV3,
    DebuggingHarnessV3,
    TaskPort,
    TrialPort,
)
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
    "HARNESS_V3",
    "HarnessSpecV3",
    "HarnessV3",
    "PreparingHarnessV3",
    "DebuggingHarnessV3",
    "TaskPort",
    "TrialPort",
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
    """Explicit trusted factories. V3 runs use one fresh instance per trial."""

    def __init__(self, *, reserved: Callable[[str], bool] | None = None):
        self._reserved = reserved
        self._factories = {}
        self._v3 = set()

    def register(self, factory):
        _, spec = checked_harness(factory)
        if self._reserved and self._reserved(spec.name):
            raise ValueError("Cannot replace a built-in harness")
        if spec.name in self._factories:
            raise ValueError("Harness already registered")
        if isinstance(spec, HarnessSpecV3):
            self._v3.add(spec.name)
        self._factories[spec.name] = lambda: checked_harness(factory, spec)[0]
        return spec

    def v3_factories(self) -> dict[str, Callable]:
        """Read a snapshot of this host's registered V3 methods."""
        return {name: self._factories[name] for name in self._v3}

    def factory(self, name: str):
        """Resolve a registered factory. Its identity is checked at every instantiation."""
        return self._factories[name]

    def __contains__(self, name: str):
        return name in self._factories

    def develop(self, name: str, config: dict, **bindings) -> dict:
        """Prepare a registered method. Pass this result as prepared= to evaluate()."""
        if name in self._v3:
            from alpha_agent.rigo.evaluation.v3.config import resolve_method

            _, method = resolve_method({"name": name, "settings": config.get("settings", {})}, self.v3_factories())
            harness = self.factory(name)()
            if not callable(getattr(harness, "prepare", None)):
                raise ValueError("This method has no offline preparation phase")
            return harness.prepare(
                bindings["development"],
                bindings.get("model"),
                bindings["tools"],
                experience=bindings.get("experience", {}),
                settings=method["settings"],
            )
        from alpha_agent.rigo.evaluation import run_development

        return run_development(
            {"episode_role": "task_debugging", **config}, harness_factory=self._factories[name], **bindings
        )

    def evaluate(self, name: str, config: dict, **bindings) -> dict:
        """Run a trusted registration with caller-supplied, host-owned backend and model factories."""
        if name in self._v3:
            from alpha_agent.rigo.evaluation.v3.config import plan_experiment
            from alpha_agent.rigo.evaluation.v3.engine import run_experiment as run_trials

            method = config.get("harness", {"name": name})
            if method.get("name") != name:
                raise ValueError("Harness name does not match the selected registration")
            plan = plan_experiment(
                {**config, "harness": method},
                factories=self.v3_factories(),
                resolve_cases=bindings.pop("resolve_cases", None),
            )
            emit, cancelled = bindings.pop("emit", None), bindings.pop("cancelled", None)
            return run_trials(
                plan,
                bindings=lambda task: {**bindings, "harness_factory": self.factory(name)},
                emit=emit,
                cancelled=cancelled,
            )
        from alpha_agent.rigo.evaluation import run_experiment

        return run_experiment(config, harness_factory=self._factories[name], **bindings)


__all__.append("HarnessRegistry")
