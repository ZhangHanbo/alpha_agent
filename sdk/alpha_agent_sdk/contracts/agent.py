"""Portable component identities and readiness evidence."""

from typing import Any

from ._record import Record


class Revision(Record):
    parent_sha256: str
    candidate_sha256: str
    changes: list[Record]
    evidence: Record
    decision: str
    commit: str
    dirty: bool
    digest: str | None


class ComponentIdentity(Record):
    name: str
    version: str | None
    revision: Revision | str | None
    digest: str | None
    capabilities: list[str]


class Case(Record):
    id: str
    suite: str
    task_id: str | int
    seed: int
    split: str
    initial_state_index: int
    faults: list[Record]


class RunPlan(Record):
    config: Record
    cases: list[Case]
    episodes: list[Record]
    checks: list[Record]
    components: dict[str, ComponentIdentity]
    requirements: list[Any]
    blockers: list[Any]


class ReadinessReport(Record):
    status: str
    checks: list[Record]
    evidence: Record | str
    ready: bool
    requirements: list[Any]
    blockers: list[Any]
    warnings: list[Any]
    components: dict[str, ComponentIdentity]
