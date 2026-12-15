"""Inference proposals and policy lifecycle, without motion authority."""

from collections.abc import Mapping
from typing import Any, Protocol, TypeAlias, runtime_checkable

from ._record import Record

POLICY_VERSION = "hive.learned/v1"
LIBERO_ACTION = "libero.normalized_delta7/v1"


class LearnedPolicySpec(Record):
    policy_id: str
    revision: str
    checkpoint_sha256: str | None
    preprocess: str
    applicability: list[str]
    observations: list[str]
    conditioning: list[str]
    output: str
    action_contract: str
    geometry: str
    control_hz: float | None
    predict_horizon: int
    execute_horizon: int
    replan_horizon: int
    availability: str
    reason: str
    schema: str
    output_mode: str
    diagnostic: bool
    supports_trial_id: bool


class ActionChunk(Record):
    actions: Any
    action_contract: str


class GraspCandidates(Record):
    poses: Any
    scores: Any
    contacts: Any
    candidate_ids: list[int]
    frame: str
    status: str


class TargetPose(Record):
    position_m: Any
    quaternion_xyzw: Any
    frame: str


PolicyPrediction: TypeAlias = ActionChunk | GraspCandidates | TargetPose


@runtime_checkable
class LearnedPolicyPort(Protocol):
    def describe(self) -> LearnedPolicySpec: ...
    def open(self, episode_id: str, skill_call_id: str, *, trial_id: str | None = None) -> None: ...
    def infer(
        self,
        observation: Mapping[str, Any],
        *,
        control_step: int,
        episode_id: str | None = None,
        trial_id: str | None = None,
        skill_call_id: str | None = None,
        request_id: str | None = None,
        observation_id: str | None = None,
    ) -> PolicyPrediction: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...
