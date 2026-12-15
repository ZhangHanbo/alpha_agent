"""Public application facade. Importing this module requires only Python."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import _binding
from .configuration import RunConfig
from .episode import Episode
from .evaluation import EvaluationClient
from .registry import ComponentRegistry, PluginManager, StationManager
from ..contracts import (
    CollectionResult,
    EpisodeBundle,
    MatrixResult,
    ReadinessReport,
    ReplayResult,
    RunPlan,
    RunResult,
    ValidationReport,
)

Config = RunConfig | str | Path | dict[str, Any]
Output = str | Path


def _wire(value: Any) -> Any:
    return value.to_dict() if hasattr(value, "to_dict") else value


class Rigo:
    """One runtime client. Machine-local settings stay separate from portable configs."""

    def __init__(self, *, local: str | Path | None = None):
        self._local = Path(local).expanduser().absolute() if local is not None else None
        self._registry = ComponentRegistry(self._local)
        self._evaluation = EvaluationClient(self._local, self._registry)

    @property
    def evaluation(self) -> EvaluationClient:
        """Plan and score V3 task trials or evaluate a legacy V2 simulation schedule."""
        return self._evaluation

    @property
    def registry(self) -> ComponentRegistry:
        return self._registry

    @property
    def plugins(self) -> PluginManager:
        return PluginManager(self._local)

    @property
    def stations(self) -> StationManager:
        return StationManager()

    def _plan(self, config, partition, case_ids):
        return _binding("client").Plan(_wire(config), self._local, partition, case_ids, self._registry)

    def preview(
        self, config: Config, *, partition: str = "development", case_ids: Sequence[str] | None = None
    ) -> RunPlan:
        """Resolve cases and component digests without starting a worker or contacting a model."""
        return RunPlan.from_dict(self._plan(config, partition, case_ids).preview())

    def doctor(self, config: Config, *, probe_models: bool = False) -> ReadinessReport:
        """Inspect local requirements. Explicit probing sends a model request."""
        return ReadinessReport.from_dict(
            _binding("client").doctor(_wire(config), self._local, probe_models, self._registry)
        )

    def run(
        self, config: Config, *, output: Output, partition: str = "development", case_ids: Sequence[str] | None = None
    ) -> RunResult:
        """Run one simulation campaign in a new output directory."""
        return RunResult.from_dict(self._plan(config, partition, case_ids).execute(output))

    def episode(self, config: Config, *, case_id: str, output: Output) -> Episode:
        """Open a development case for a caller-controlled simulation loop."""
        return Episode(self._plan(config, "development", [case_id]).manual(output))

    def collect(self, config: Config, *, output: Output, case_ids: Sequence[str] | None = None) -> CollectionResult:
        """Collect verified demonstrations from the training split only."""
        return CollectionResult.from_dict(self._plan(config, "train", case_ids).execute(output, collect=True))

    def matrix(self, config: Config, *, variations: Mapping[str, Mapping[str, Any]], output: Output) -> MatrixResult:
        """Run a baseline and named single-component replacements on identical development cases."""
        cells = {name: {key: _wire(value) for key, value in row.items()} for name, row in variations.items()}
        return MatrixResult.from_dict(
            _binding("client").matrix(_wire(config), self._local, cells, output, self._registry)
        )

    def inspect(self, path: Output) -> EpisodeBundle:
        """Read an existing episode bundle without executing any action."""
        from .. import recordings

        return recordings.inspect(path)

    def validate(self, path: Output) -> ValidationReport:
        """Verify the indexed files and episode evidence."""
        from .. import recordings

        return recordings.validate(path)

    def replay(self, path: Output, *, output: Output) -> ReplayResult:
        """Produce an offline replay from archived evidence."""
        from .. import recordings

        return recordings.replay(path, output=output)

    def resimulate(self, path: Output, *, output: Output) -> ReplayResult:
        """Explicitly run recorded simulation actions again in a worker."""
        from .. import recordings

        return recordings.resimulate(path, output=output)
