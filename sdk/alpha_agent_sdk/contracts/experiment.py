"""Portable v2 experiment inputs and typed snapshots of the host's ledger."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ._record import Record
from .v2 import HARNESS_V2


@dataclass(frozen=True)
class ExperimentConfig:
    """A v2 simulation schedule. Model names reference profiles, never credentials.

    For native AlphaGym use case_ids to select an exact set of catalog entries.
    Studio owns its registries and accepts named profiles and explicit seeds.
    """

    harness: str
    model: str | None = None
    tools: str | dict[str, Any] | None = None
    environment: str = "playground.franka"
    task: str | None = None
    backend: Literal["native", "studio"] = "native"
    contract: str = HARNESS_V2
    revision_limits: list[int] | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    experience: str | dict[str, Any] | None = None
    continual: bool = False
    max_calls: int = 64
    max_controls: int = 1000
    max_wall_s: float = 900
    max_controls_per_call: int | None = None
    case_ids: list[str] | None = None
    seeds: list[int] | None = None
    partition: str = "development"
    cases: list[dict[str, Any]] | None = None
    env_options: dict[str, Any] | None = None
    studio_url: str | None = None
    init_mode: Literal["saved", "seeded"] | None = None
    library_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON fields for the SDK or an experiment file."""
        return {k: v for k, v in asdict(self).items() if v is not None}


class TrialResult(Record):
    """One realized simulator reset inside an episode, including unsuccessful starts."""

    id: str
    ready: bool
    reset_digest: str | None
    reset_s: float | None
    controls: int
    programs: list[Record]
    tools: list[Record]


class RevisionRecord(Record):
    """One executable change that actually started. Rejections stay in the event log."""

    number: int
    trial_id: str
    request_id: str
    mode: str
    digest: str
    source: str
    diff: str
    program_ok: bool
    elapsed_s: float


class RecoveryRecord(Record):
    """A declared or inferred recovery linked to a failed request."""

    trial_id: str
    effect_id: str
    program_digest: str | None
    cause: str
    goal: str
    source: str
    status: str
    elapsed_s: float
    requests: list[str]


class ScoredEpisode(Record):
    """A single host budget across trials, with its role and native outcome."""

    id: str
    experiment_id: str
    episode_id: str
    episode_role: str
    seed: int | None
    revision_limit: int
    revisions: int | None
    status: str
    task_success: bool | None
    program_ok: bool | None
    protocol_success: bool | None
    termination_reason: str | None
    calls: int
    controls: int
    online_s: float
    finalize_s: float
    initial_generation_s: float | None
    debug_s: float
    recovery_s: float | None
    tool_s: float
    cost_usd: float | None
    model_digest: str | None
    experience_digest: str
    trials: list[TrialResult]
    revision_history: list[RevisionRecord]
    recoveries: list[RecoveryRecord] | None


class PreparationResult(Record):
    """A frozen native artifact or Studio ID with preparation costs and provenance."""

    id: str
    status: str
    contract: str
    backend: str
    role: str
    task: str | None
    artifact: Record | str
    provenance: Record
    metrics: Record
    trials: list[ScoredEpisode]
    digest: str
    output: str


class ExperimentReport(Record):
    """A scored schedule. Missing evidence and costs stay null."""

    id: str
    status: str
    contract: str
    backend: str
    episodes: list[ScoredEpisode]
    summary: list[Record]
    revision_limits: list[int]
    task_preparation: Record | None
    pairs: list[Record]
    paired_count: int
    comparison: str
    billing: Record
    continual: bool
    branches: dict[str, list[Record]]
    offline_preparation: Record | None
    digest: str
    output: str
