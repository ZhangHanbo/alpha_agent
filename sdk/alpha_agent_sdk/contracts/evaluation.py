"""Experiment results and independent evidence checks."""

from ._record import Record
from .agent import ComponentIdentity
from .episode import EpisodeResult

BUNDLE_VERSION = "rigo.bundle/v1"
EVENT_VERSION = "rigo.event/v1"


class RunResult(Record):
    complete: bool
    episodes: list[EpisodeResult]
    summary: Record
    output: str
    components: dict[str, ComponentIdentity]


class CollectionResult(RunResult):
    demonstrations_verified: int


class MatrixResult(Record):
    complete: bool
    runs: list[RunResult]
    summary: Record
    output: str


class EpisodeBundle(Record):
    episode: str
    version: str
    complete: bool
    result: Record | None
    turns: list[Record]
    events: Record
    missing: list[str]
    errors: list[str]
    reason: str | None


class ValidationReport(Record):
    valid: bool
    complete: bool
    errors: list[str]


class ReplayResult(Record):
    output: str
    mode: str
    deterministic: bool | None
    original_calls: int | None
    replay_calls: int | None
    first_different_turn: int | None
