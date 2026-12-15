"""Expose evaluation catalogs and provenance to application clients."""

from ..drivers.vlm.checkpoint import policy_provenance, with_checkpoint
from ..eval import EvaluatorAnnex, summarize_evaluations
from ..eval.catalog import EVALUATION_PARTITIONS, TEST_SPLITS, available_partitions, select_cases, supports_oracle
from ..eval.protocol import check_qualification, compare_episode_identities, episode_provenance
from ..eval.protocol import freeze_evaluation as _freeze_evaluation

__all__ = [
    "EVALUATION_PARTITIONS",
    "TEST_SPLITS",
    "EvaluatorAnnex",
    "available_partitions",
    "check_qualification",
    "compare_episode_identities",
    "episode_provenance",
    "evaluation_annex",
    "freeze_evaluation",
    "select_cases",
    "summarize_evaluations",
    "supports_oracle",
    "with_checkpoint",
]


def evaluation_annex(result, complete):
    """Keep native evidence intact while excluding abandoned runs from scored populations."""
    annex = result["evaluator_annex"]
    interrupted = result.get("reason") in {"operator_stop", "host_eof", "host_error", "client_eof"}
    if (not complete or interrupted) and annex["status"] == "completed":
        return {**annex, "status": "incomplete"}
    return annex


def freeze_evaluation(output, config, cases, *, partition, client, qualification=False, policy_identity=None):
    return _freeze_evaluation(
        output,
        config,
        cases,
        partition=partition,
        client=client,
        qualification=qualification,
        policy_identity=policy_provenance(config, client) if policy_identity is None else policy_identity,
    )
