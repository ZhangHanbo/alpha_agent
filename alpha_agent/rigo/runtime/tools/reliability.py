"""Measure qualified tools and track anomalous outcomes within one episode."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from math import ceil, isfinite
from statistics import fmean


from ...core.digest import fingerprint, is_sha256
from ...contracts import CONTRACT_VERSION, ReceiptStatus


RELIABILITY_CARD_VERSION = "rigo.tool-reliability/v1"
_CARD_FIELDS = {
    "version",
    "tool",
    "tool_version",
    "provenance",
    "qualification",
    "metrics",
    "conditions",
    "sha256",
}
_PROVENANCE_DIGESTS = {"tool_profile_sha256", "cases_sha256", "backend_sha256"}
_SAMPLE_REQUIRED = {"condition", "status", "success", "elapsed_s"}
_SAMPLE_OPTIONAL = {"confidence", "reason", "case_id", "request_id"}
_ANOMALOUS_STATUSES = {
    ReceiptStatus.FAILED,
    ReceiptStatus.ABORTED,
    ReceiptStatus.UNKNOWN,
    "interrupted",
}


def _identity(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 128


def _number(value, *, maximum=None):
    try:
        return type(value) in {int, float} and isfinite(value) and value >= 0 and (maximum is None or value <= maximum)
    except OverflowError:
        return False


def _provenance(value, *, recorded=False):
    expected = {"suite", *_PROVENANCE_DIGESTS}
    if recorded:
        expected |= {"contract", "samples_sha256"}
    if not isinstance(value, Mapping) or value.keys() != expected or not _identity(value["suite"]):
        raise ValueError(f"Tool qualification provenance requires {', '.join(sorted(expected))}")
    digests = _PROVENANCE_DIGESTS | ({"samples_sha256"} if recorded else set())
    if any(not is_sha256(value[key]) for key in digests):
        raise ValueError("Tool qualification provenance requires lowercase SHA-256 digests")
    if recorded and value["contract"] != CONTRACT_VERSION:
        raise ValueError("Tool qualification used a different Rigo contract")
    return dict(value)


def _sample(value):
    if (
        not isinstance(value, Mapping)
        or not _SAMPLE_REQUIRED <= value.keys()
        or value.keys() - _SAMPLE_REQUIRED - _SAMPLE_OPTIONAL
    ):
        raise ValueError("A qualification sample requires condition, status, success, and elapsed_s")
    if not _identity(value["condition"]):
        raise ValueError("Qualification condition must be a nonempty name")
    try:
        status = ReceiptStatus(value["status"]).value
    except ValueError as error:
        raise ValueError("Invalid tool status in qualification sample") from error
    if value["success"] is not None and type(value["success"]) is not bool:
        raise ValueError("A qualification success label must be Boolean or null")
    if not _number(value["elapsed_s"]):
        raise ValueError("Qualification latency must be finite and nonnegative")
    confidence = value.get("confidence")
    if confidence is not None and not _number(confidence, maximum=1):
        raise ValueError("Qualification confidence must be a probability or null")
    for key in ("reason", "case_id", "request_id"):
        if key in value and not _identity(value[key]):
            raise ValueError(f"Qualification {key} must be a nonempty identifier")
    return {
        **value,
        "status": status,
        "elapsed_s": float(value["elapsed_s"]),
        "confidence": float(confidence) if confidence is not None else None,
    }


def _calibration(samples, bins):
    by_bin = defaultdict(list)
    for sample in samples:
        confidence, success = sample["confidence"], sample["success"]
        if confidence is not None and success is not None:
            by_bin[min(bins - 1, int(confidence * bins))].append((confidence, success))
    cells = []
    for index, values in sorted(by_bin.items()):
        cells.append(
            {
                "index": index,
                "count": len(values),
                "mean_confidence": fmean(confidence for confidence, _ in values),
                "accuracy": fmean(success for _, success in values),
            }
        )
    count = sum(cell["count"] for cell in cells)
    return {
        "count": count,
        "bins": bins,
        "occupied_bins": cells,
        "ece": (
            sum(cell["count"] * abs(cell["mean_confidence"] - cell["accuracy"]) for cell in cells) / count
            if count
            else None
        ),
    }


def _metrics(samples, bins):
    timings = sorted(sample["elapsed_s"] for sample in samples)
    longest = timings[-1]
    lower_middle, upper_middle = timings[(len(timings) - 1) // 2], timings[len(timings) // 2]
    labeled = [sample["success"] for sample in samples if sample["success"] is not None]
    failures = Counter(
        sample.get("reason", sample["status"] if sample["status"] != "ok" else "effect_mismatch")
        for sample in samples
        if sample["success"] is False or (sample["success"] is None and sample["status"] != "ok")
    )
    return {
        "samples": len(samples),
        "labeled_samples": len(labeled),
        "successes": sum(labeled),
        "success_rate": fmean(labeled) if labeled else None,
        "statuses": dict(sorted(Counter(sample["status"] for sample in samples).items())),
        "errors": dict(sorted(failures.items())),
        "latency_s": {
            "mean": longest * fmean(value / longest for value in timings) if longest else 0.0,
            "p50": lower_middle + (upper_middle - lower_middle) / 2,
            "p95": timings[ceil(0.95 * len(timings)) - 1],
        },
        "calibration": _calibration(samples, bins),
    }


def build_reliability_card(
    tool,
    version,
    samples,
    *,
    provenance,
    calibration_bins=10,
    required_conditions=("nominal",),
    min_success_rate=None,
):
    """Summarize trusted outcome labels, including successful expected rejections.

    Confidence, when present, estimates the probability of a successful outcome.
    A null label contributes timing and status evidence but does not enter
    empirical success or calibration.
    """
    if not _identity(tool) or type(version) is not int or version < 1:
        raise ValueError("Qualification requires a tool name and positive tool version")
    if type(calibration_bins) is not int or not 1 <= calibration_bins <= 100:
        raise ValueError("Calibration bin count must be between 1 and 100")
    if (
        not isinstance(required_conditions, (list, tuple))
        or not required_conditions
        or (
            any(not _identity(value) for value in required_conditions)
            or len(set(required_conditions)) != len(required_conditions)
        )
    ):
        raise ValueError("Qualification requires unique condition names")
    if min_success_rate is not None and not _number(min_success_rate, maximum=1):
        raise ValueError("Minimum qualification success rate must be a probability")
    min_success_rate = 1.0 if min_success_rate is None else float(min_success_rate)
    provenance = _provenance(provenance)
    samples = [_sample(sample) for sample in samples]
    if not samples:
        raise ValueError("Qualification requires at least one sample")
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample["condition"]].append(sample)
    conditions = {name: _metrics(group, calibration_bins) for name, group in sorted(grouped.items())}
    gaps = {}
    for name in required_conditions:
        condition = conditions.get(name)
        if condition is None or condition["success_rate"] is None:
            gaps[name] = "missing_labeled_samples"
        elif condition["labeled_samples"] != condition["samples"]:
            gaps[name] = "unlabeled_samples"
        elif condition["success_rate"] < min_success_rate:
            gaps[name] = "below_minimum_success_rate"
    card = {
        "version": RELIABILITY_CARD_VERSION,
        "tool": tool,
        "tool_version": version,
        "provenance": {**provenance, "contract": CONTRACT_VERSION, "samples_sha256": fingerprint(samples)},
        "qualification": {
            "passed": not gaps,
            "required_conditions": sorted(required_conditions),
            "min_success_rate": min_success_rate,
            "gaps": gaps,
        },
        "metrics": _metrics(samples, calibration_bins),
        "conditions": conditions,
    }
    return {**card, "sha256": fingerprint(card)}


def validate_reliability_card(card, *, tool=None, version=None, expected_provenance=None):
    """Verify the stored card and optionally pin its current tool identity."""
    if (
        not isinstance(card, dict)
        or card.keys() != _CARD_FIELDS
        or card["version"] != RELIABILITY_CARD_VERSION
        or not is_sha256(card["sha256"])
    ):
        raise ValueError("Invalid or unsupported tool reliability card")
    if not _identity(card["tool"]) or type(card["tool_version"]) is not int or card["tool_version"] < 1:
        raise ValueError("Invalid tool identity in reliability card")
    if (tool is not None and card["tool"] != tool) or (version is not None and card["tool_version"] != version):
        raise ValueError("Reliability card does not match the resolved tool version")
    provenance = _provenance(card["provenance"], recorded=True)
    if expected_provenance is not None:
        if not isinstance(expected_provenance, Mapping) or any(
            key not in provenance or provenance[key] != value for key, value in expected_provenance.items()
        ):
            raise ValueError("Tool reliability card was qualified with different provenance")
    qualification = card["qualification"]
    if (
        not isinstance(qualification, dict)
        or type(qualification.get("passed")) is not bool
        or not isinstance(card["metrics"], dict)
        or not isinstance(card["conditions"], dict)
    ):
        raise ValueError("Invalid statistics or qualification status in reliability card")
    payload = {key: value for key, value in card.items() if key != "sha256"}
    if fingerprint(payload) != card["sha256"]:
        raise ValueError("Tool reliability card checksum failed")
    return deepcopy(card)


class ToolCircuitBreaker:
    """Degrade and then disable a repeatedly anomalous tool for one episode."""

    def __init__(self, *, degrade_after=2, disable_after=4):
        if type(degrade_after) is not int or type(disable_after) is not int or not 0 < degrade_after < disable_after:
            raise ValueError("Circuit breaker thresholds must be positive and increasing")
        self._degrade_after = degrade_after
        self._disable_after = disable_after
        self.reset()

    def reset(self):
        self._anomalies = Counter()

    def state(self, tool):
        count = self._anomalies[tool]
        if count >= self._disable_after:
            return "disabled"
        if count >= self._degrade_after:
            return "degraded"
        return "healthy"

    def observe(self, tool, receipt):
        """Record one unique committed receipt and return any state transition."""
        if hasattr(receipt, "to_dict"):
            receipt = receipt.to_dict()
        before = self.state(tool)
        if before == "disabled" or receipt.get("status") == ReceiptStatus.REJECTED:
            return None
        verification = receipt.get("verification") or {}
        if receipt.get("status") not in _ANOMALOUS_STATUSES and verification.get("verdict") != "violated":
            return None
        self._anomalies[tool] += 1
        after = self.state(tool)
        if before == after:
            return None
        return {"tool": tool, "state": after, "anomalies": self._anomalies[tool]}
