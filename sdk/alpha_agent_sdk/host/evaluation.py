"""Synchronous evaluation client for the installed Rigo host and an optional local Studio."""

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from . import _binding
from .registry import ComponentRegistry
from ..contracts import ExperimentConfig, ExperimentReport, PreparationResult, Record
from ..contracts.v3 import HARNESS_V3, ExperimentConfigV3, ExperimentReportV3, HarnessSpecV3

Config = ExperimentConfigV3 | ExperimentConfig | dict | str | Path


class EvaluationClient:
    """One trusted harness registry per Rigo instance, sharing its model profiles."""

    def __init__(self, local: Path | None, components: ComponentRegistry):
        self._local = local
        self._components = components
        self.registry = components.methods

    def _execute(self, config, output, **options):
        if isinstance(config, ExperimentConfig | ExperimentConfigV3):
            config = config.to_dict()
        return _binding("evaluation").run(
            config,
            local=self._local,
            components=self._components,
            registry=self.registry,
            output=output,
            **{key: value for key, value in options.items() if value is not None},
        )

    def harnesses(self) -> list[HarnessSpecV3]:
        """Inspect methods trusted by the local host and enabled isolated AlphaGym plugins."""
        factories = _binding("trial_evaluation").installed(self._local, self.registry)
        return [factory().describe() for factory in factories.values()]

    def plan(self, config: Config) -> Record:
        """Resolve V3 method defaults, partitions and budgets without initialization."""
        if isinstance(config, ExperimentConfigV3):
            config = config.to_dict()
        return Record.from_dict(
            _binding("evaluation").plan(config, local=self._local, registry=self.registry, components=self._components)
        )

    def preflight(self, config: Config, *, probe: bool = False) -> Record:
        """Validate local dependencies. Only probe=True may contact a model endpoint."""
        if isinstance(config, ExperimentConfigV3):
            config = config.to_dict()
        return Record.from_dict(_binding("evaluation").preflight(config, self._components, probe=probe))

    def prepare(
        self,
        config: Config,
        *,
        task: str | None = None,
        seeds: Iterable[int] | None = None,
        case_ids: Iterable[str] | None = None,
        role: Literal["task_debugging", "development"] = "task_debugging",
        output: str | Path | None = None,
    ) -> PreparationResult:
        """Run a separate preparation pool. Target-task work is charged once per comparison group."""
        return PreparationResult.from_dict(
            self._execute(config, output, prepare=True, role=role, task=task, seeds=seeds, case_ids=case_ids)
        )

    def evaluate(
        self,
        config: Config,
        *,
        prepared: PreparationResult | dict | str | Path | None = None,
        task: str | None = None,
        seeds: Iterable[int] | None = None,
        case_ids: Iterable[str] | None = None,
        revision_limits: Iterable[int] | None = None,
        emit=None,
        cancelled=None,
        host_run_id: str | None = None,
        expected_config_digest: str | None = None,
        output: str | Path | None = None,
    ) -> ExperimentReport | ExperimentReportV3:
        """Score disjoint cases with an optional preparation snapshot, JSON path or directory."""
        if isinstance(prepared, PreparationResult):
            prepared = prepared.to_dict()
        result = self._execute(
            config,
            output,
            prepare=False,
            prepared=prepared,
            task=task,
            seeds=seeds,
            case_ids=case_ids,
            revision_limits=revision_limits,
            emit=emit,
            cancelled=cancelled,
            host_run_id=host_run_id,
            expected_config_digest=expected_config_digest,
        )
        report = (
            ExperimentReportV3 if result.get("contract") in (HARNESS_V3, "alpha.eval.report/v1") else ExperimentReport
        )
        return report.from_dict(result)

    def verify(self, directory: str | Path) -> Record:
        """Recompute report metrics and verify the local evidence inventory."""
        return Record.from_dict(_binding("evaluation").verify(directory))

    def compare(self, left: str | Path, right: str | Path, *, variables: Iterable[str] = ()) -> Record:
        """Pair verified runs. Declare intentional changes such as variables=["model"]."""
        return Record.from_dict(_binding("evaluation").compare(left, right, variables=variables))

    def billing(self, reports: Iterable[ExperimentReport]) -> Record:
        """Reconcile reused preparations and duplicate reports by source and episode ID."""
        return Record.from_dict(_binding("evaluation").billing_for([r.to_dict() for r in reports]))
