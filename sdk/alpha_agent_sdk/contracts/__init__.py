"""Lightweight, dependency-free public contracts for Rigo SDK clients."""

from ._record import Record
from .agent import Case, ComponentIdentity, ReadinessReport, Revision, RunPlan
from .environment import EnvironmentDescription, EnvironmentPort
from .episode import CameraFrame, EpisodePort, EpisodeResult, EpisodeView, Observation, RemainingBudget, TurnResult
from .errors import ContractError, MissingDependencyError, PolicyError, SDKError
from .evaluation import (
    BUNDLE_VERSION,
    EVENT_VERSION,
    CollectionResult,
    EpisodeBundle,
    MatrixResult,
    ReplayResult,
    RunResult,
    ValidationReport,
)
from .experiment import (
    ExperimentConfig,
    PreparationResult,
    TrialResult,
    RevisionRecord,
    RecoveryRecord,
    ScoredEpisode,
    ExperimentReport,
)
from .harness import HARNESS_VERSION, DevelopmentPort, HostedHarness, PreparingHarness
from .model import ModelCompletion, ModelIdentity, ModelPort, ModelReadiness
from .policy import (
    LIBERO_ACTION,
    POLICY_VERSION,
    ActionChunk,
    GraspCandidates,
    LearnedPolicyPort,
    LearnedPolicySpec,
    PolicyPrediction,
    TargetPose,
)
from .tools import Proposal, ToolCall, ToolPort, ToolReceipt, ToolSpec, Verification

CONTRACT_VERSION = "rigo.contract/v1"

__all__ = [
    "BUNDLE_VERSION",
    "CONTRACT_VERSION",
    "EVENT_VERSION",
    "HARNESS_VERSION",
    "LIBERO_ACTION",
    "POLICY_VERSION",
    "ActionChunk",
    "CameraFrame",
    "Case",
    "CollectionResult",
    "ComponentIdentity",
    "ContractError",
    "DevelopmentPort",
    "EnvironmentDescription",
    "EnvironmentPort",
    "EpisodeBundle",
    "EpisodePort",
    "EpisodeResult",
    "EpisodeView",
    "GraspCandidates",
    "HostedHarness",
    "LearnedPolicyPort",
    "LearnedPolicySpec",
    "MatrixResult",
    "MissingDependencyError",
    "ModelCompletion",
    "ModelIdentity",
    "ModelPort",
    "ModelReadiness",
    "Observation",
    "PolicyError",
    "PolicyPrediction",
    "PreparingHarness",
    "Proposal",
    "ReadinessReport",
    "Record",
    "RemainingBudget",
    "ReplayResult",
    "Revision",
    "RunPlan",
    "RunResult",
    "SDKError",
    "TargetPose",
    "ToolCall",
    "ToolPort",
    "ToolReceipt",
    "ToolSpec",
    "TurnResult",
    "ValidationReport",
    "Verification",
]

from .v2 import (
    HARNESS_V2,
    Artifact,
    EpisodePortV2,
    ExperienceSnapshot,
    HarnessResult,
    HarnessSpec,
    HarnessV2,
    PreparingHarnessV2,
)

__all__ += [
    "ExperimentConfig",
    "PreparationResult",
    "TrialResult",
    "RevisionRecord",
    "RecoveryRecord",
    "ScoredEpisode",
    "ExperimentReport",
    "HARNESS_V2",
    "Artifact",
    "EpisodePortV2",
    "ExperienceSnapshot",
    "HarnessResult",
    "HarnessSpec",
    "HarnessV2",
    "PreparingHarnessV2",
]

from .v3 import (
    HARNESS_V3,
    HarnessSpecV3,
    HarnessV3,
    PreparingHarnessV3,
    DebuggingHarnessV3,
    TaskPort,
    TrialPort,
    ExperimentConfigV3,
    TrialResultV3,
    TaskResultV3,
    ExperimentReportV3,
)

__all__ += [
    "HARNESS_V3",
    "HarnessSpecV3",
    "HarnessV3",
    "PreparingHarnessV3",
    "DebuggingHarnessV3",
    "TaskPort",
    "TrialPort",
    "ExperimentConfigV3",
    "TrialResultV3",
    "TaskResultV3",
    "ExperimentReportV3",
]
