from copy import deepcopy
import json

import pytest

from alpha_agent.rigo.runtime.tools.reliability import (
    ToolCircuitBreaker,
    build_reliability_card,
    validate_reliability_card,
)


PROVENANCE = {
    "suite": "alphagym",
    "tool_profile_sha256": "a" * 64,
    "cases_sha256": "b" * 64,
    "backend_sha256": "c" * 64,
}


def test_reliability_card_keeps_status_separate_from_trusted_effect():
    samples = [
        {"condition": "nominal", "status": "ok", "success": True, "elapsed_s": 1, "confidence": 0.8},
        {"condition": "nominal", "status": "ok", "success": False, "elapsed_s": 3, "confidence": 0.7},
        {"condition": "stale", "status": "rejected", "success": True, "elapsed_s": 0.1, "reason": "stale_observation"},
        {"condition": "tool_timeout", "status": "failed", "success": None, "elapsed_s": 4, "reason": "tool_timeout"},
    ]
    card = build_reliability_card(
        "ee_move",
        1,
        samples,
        provenance=PROVENANCE,
        calibration_bins=2,
        required_conditions=("nominal", "stale"),
        min_success_rate=0.5,
    )
    assert card["qualification"]["passed"]
    assert card["metrics"]["samples"] == 4
    assert card["metrics"]["labeled_samples"] == 3
    assert card["metrics"]["success_rate"] == pytest.approx(2 / 3)
    nominal = card["conditions"]["nominal"]
    assert nominal["statuses"] == {"ok": 2}
    assert nominal["errors"] == {"effect_mismatch": 1}
    assert nominal["latency_s"] == {"mean": 2.0, "p50": 2.0, "p95": 3.0}
    assert nominal["calibration"]["count"] == 2
    assert nominal["calibration"]["ece"] == pytest.approx(0.25)
    assert card["conditions"]["stale"]["errors"] == {}
    assert card["conditions"]["tool_timeout"]["success_rate"] is None
    assert card["conditions"]["tool_timeout"]["calibration"]["ece"] is None
    assert card["conditions"]["tool_timeout"]["errors"] == {"tool_timeout": 1}
    restored = json.loads(json.dumps(card))
    assert validate_reliability_card(restored, tool="ee_move", version=1, expected_provenance=PROVENANCE) == card


def test_card_checks_qualification_gaps_and_telemetry_identity():
    card = build_reliability_card(
        "grasp",
        2,
        [{"condition": "nominal", "status": "failed", "success": False, "elapsed_s": 0}],
        provenance=PROVENANCE,
        required_conditions=("nominal", "fault"),
        min_success_rate=0.8,
    )
    assert not card["qualification"]["passed"]
    assert card["qualification"]["gaps"] == {
        "nominal": "below_minimum_success_rate",
        "fault": "missing_labeled_samples",
    }
    with pytest.raises(ValueError, match="resolved tool version"):
        validate_reliability_card(card, tool="grasp", version=1)
    with pytest.raises(ValueError, match="different provenance"):
        validate_reliability_card(card, expected_provenance={"backend_sha256": "d" * 64})
    tampered = deepcopy(card)
    tampered["qualification"]["passed"] = True
    with pytest.raises(ValueError, match="checksum"):
        validate_reliability_card(tampered)


@pytest.mark.parametrize(
    "sample_patch",
    [
        {"confidence": 1.5},
        {"confidence": float("nan")},
        {"elapsed_s": float("inf")},
        {"success": 1},
        {"status": "passed"},
        {"case_id": ""},
    ],
)
def test_invalid_qualification_rows_cannot_be_stamped(sample_patch):
    sample = {"condition": "nominal", "status": "ok", "success": True, "elapsed_s": 1, **sample_patch}
    with pytest.raises(ValueError, match="[Qq]ualification"):
        build_reliability_card("ee_move", 1, [sample], provenance=PROVENANCE)


def test_qualification_checks_all_provenance_digests():
    sample = {"condition": "nominal", "status": "ok", "success": True, "elapsed_s": 1}
    with pytest.raises(ValueError, match="SHA-256"):
        build_reliability_card("grasp", 1, [sample], provenance={**PROVENANCE, "backend_sha256": "latest"})


def test_required_outcomes_must_be_labeled_and_pass_by_default():
    sample = {"condition": "nominal", "status": "ok", "success": True, "elapsed_s": 1}
    for label, gap in ((None, "unlabeled_samples"), (False, "below_minimum_success_rate")):
        card = build_reliability_card("grasp", 1, [sample, {**sample, "success": label}], provenance=PROVENANCE)
        assert card["qualification"]["gaps"] == {"nominal": gap}
        assert not card["qualification"]["passed"]


def test_circuit_breaker_ignores_guard_rejections_and_tracks_episode_anomalies():
    breaker = ToolCircuitBreaker(degrade_after=2, disable_after=3)
    fail = {"status": "failed"}
    assert breaker.observe("grasp", {"status": "rejected", "reason": "stale_observation"}) is None
    assert breaker.observe("grasp", fail) is None
    assert breaker.observe("grasp", {"status": "ok", "verification": {"verdict": "inconclusive"}}) is None
    assert breaker.state("grasp") == "healthy"
    assert breaker.observe("grasp", {"status": "ok", "verification": {"verdict": "violated"}}) == {
        "tool": "grasp",
        "state": "degraded",
        "anomalies": 2,
    }
    assert breaker.observe("grasp", {"status": "ok"}) is None
    assert breaker.observe("grasp", {"status": "aborted"}) == {"tool": "grasp", "state": "disabled", "anomalies": 3}
    assert breaker.observe("grasp", fail) is None
    assert breaker.state("place") == "healthy"
    breaker.reset()
    assert breaker.state("grasp") == "healthy"
