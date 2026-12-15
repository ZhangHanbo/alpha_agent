"""Evaluator-only evidence, causal labels, and benchmark metrics."""

from collections import Counter, defaultdict
from copy import deepcopy
import math

from ..recording.artifacts import write_new_json
from .faults import as_mapping, fault_schedule_digest


_DECISIONS = ("execute", "gather", "switch", "recover", "finish", "escalate")
_CAUSES = frozenset({"grounding", "perception", "execution", "physics", "precondition", "unknown"})
_OBSERVATION_TOOLS = frozenset({"observe", "focus_view", "project_target", "segment", "observe_region", "probe"})
_RECOVERY_TOOLS = frozenset({"hold", "stop", "retract", "safe_pose"})
_FAULT_RESPONSE = {"perception": "gather", "feedback": "gather", "tool": "switch", "execution": "recover"}


def _value(value):
    return getattr(value, "value", value)


def _metadata(value):
    return {} if value is None else as_mapping(value)


def _receipt_decisions(receipt):
    return {_value(_metadata(verdict).get("decision")) for verdict in receipt.get("verdicts", ())}


def _verification(receipt):
    return _metadata(receipt.get("verification"))


def _observed_decision(call, receipt, previous):
    intent = _metadata(call.get("intent"))
    declared = _value(intent.get("decision"))
    if declared in _DECISIONS:
        return {"value": declared, "source": "declared"}
    tool = call.get("tool")
    if not tool:
        return {"value": None, "source": "missing"}
    if tool in {"finish", "escalate"}:
        value = tool
    elif tool in _OBSERVATION_TOOLS or any(
        _value(_metadata(verdict).get("effect")) in {"none", "sense_motion"} for verdict in receipt.get("verdicts", ())
    ):
        value = "gather"
    elif tool in _RECOVERY_TOOLS:
        value = "recover"
    elif previous and _value(previous["receipt"].get("status")) == "rejected":
        value = "switch" if tool != previous["tool"] or call.get("args") != previous["args"] else "execute"
    elif previous and (
        _value(previous["receipt"].get("status")) in {"failed", "aborted"}
        or _value(_verification(previous["receipt"]).get("verdict")) == "violated"
    ):
        value = "recover"
    else:
        value = "execute"
    return {"value": value, "source": "inferred"}


def _next_decision(receipt, events, truth):
    status = _value(receipt.get("status"))
    if status in {"interrupted", "unknown"}:
        return {"value": "escalate", "source": "receipt"}
    trusted = _value(truth.get("next_decision")) if truth is not None else None
    if trusted in _DECISIONS:
        return {"value": trusted, "source": "ground_truth"}
    if events:
        # Reconcile the strongest actual effect before handling softer sensor changes.
        responses = {_FAULT_RESPONSE[event["family"]] for event in events}
        value = next(value for value in ("recover", "gather", "switch") if value in responses)
        return {"value": value, "source": "fault"}
    decisions = _receipt_decisions(receipt)
    verification = _value(_verification(receipt).get("verdict"))
    if verification == "violated" or status in {"failed", "aborted"}:
        value = "recover"
    elif "needs_evidence" in decisions or verification == "inconclusive":
        value = "gather"
    elif "deny" in decisions or status == "rejected":
        value = "switch"
    elif status == "ok":
        value = "execute"
    else:
        return {"value": None, "source": "missing"}
    return {"value": value, "source": "receipt"}


def _hypotheses(call):
    intent = _metadata(call.get("intent"))
    values = intent.get("hypotheses", intent.get("hypothesis"))
    if values is None:
        note = intent.get("note")
        if isinstance(note, str) and note.startswith("hypothesis: "):
            values = note.removeprefix("hypothesis: ").split()
    if isinstance(values, str):
        values = (values,)
    if not isinstance(values, list | tuple):
        return None
    result = [_value(value) for value in values if isinstance(_value(value), str) and _value(value) in _CAUSES]
    return result or None


class EvaluatorAnnex:
    """Record private labels keyed by request ID and ordered by episode turn."""

    def __init__(self, case):
        self._case = deepcopy(as_mapping(case))
        self._turns = []
        self._initial_faults = []

    def begin(self, *, faults=()):
        """Record sensor effects on the first observation before any decision."""
        if self._turns:
            raise RuntimeError("Initial observation evidence must precede the first turn")
        self._initial_faults.extend(deepcopy(list(faults)))

    def schedule(self, fault):
        self._case.setdefault("faults", []).append(deepcopy(fault))

    def record(self, call, receipt, *, faults=(), ground_truth=None, native_score=None, expectations=None):
        """Attach evaluator evidence to one recorded turn."""
        call, receipt = _metadata(call), as_mapping(receipt)
        ground_truth = deepcopy(_metadata(ground_truth)) if ground_truth is not None else None
        events = deepcopy(list(faults))
        previous = self._turns[-1] if self._turns else None
        if previous is None:
            initial = [event for event in events if event.get("trigger") == {"observation": 1}]
            self.begin(faults=initial)
            events = [event for event in events if event.get("trigger") != {"observation": 1}]
        if expectations is None:
            expectations = _metadata(call.get("intent")).get("expectation", ())
        self._turns.append(
            {
                "request_id": call.get("request_id", call.get("id", receipt.get("request_id"))),
                "turn": len(self._turns),
                "tool": call.get("tool"),
                "args": deepcopy(call.get("args")),
                "phase": _value(call.get("phase", "commit")),
                "expectations": [deepcopy(_metadata(expectation)) for expectation in expectations],
                "decision": _observed_decision(call, receipt, previous),
                "next_decision": _next_decision(receipt, events, ground_truth),
                "hypotheses": _hypotheses(call),
                "identified_cause": _value(ground_truth.get("cause")) if ground_truth is not None else None,
                "injected_faults": events,
                "privileged_state": deepcopy(ground_truth.get("state")) if ground_truth is not None else None,
                "true_predicates": deepcopy(ground_truth.get("predicates")) if ground_truth is not None else None,
                "irreversible_error": ground_truth.get("irreversible_error") if ground_truth is not None else None,
                "native_score": deepcopy(native_score),
                "receipt": deepcopy(receipt),
            }
        )

    def result(self, native_score=None, *, status="completed", cost=None):
        return {
            "version": "rigo.evaluator-annex/v1",
            "case_id": self._case["id"],
            "fault_schedule_sha256": fault_schedule_digest(self._case),
            "fault_schedule": deepcopy(list(self._case.get("faults", ()))),
            "legacy_condition": self._case.get("condition", "nominal"),
            "status": status,
            "native_score": deepcopy(native_score),
            "cost": deepcopy(cost),
            "initial_faults": deepcopy(self._initial_faults),
            "turns": deepcopy(self._turns),
        }

    def write(self, path, native_score=None, *, status="completed", cost=None):
        result = self.result(native_score, status=status, cost=cost)
        write_new_json(path, result)
        return result


def _rate(values):
    return {"count": len(values), "rate": sum(values) / len(values) if values else None}


def _predictions(turn):
    truth = turn.get("true_predicates")
    if not isinstance(truth, list | tuple):
        return
    expectations = turn.get("expectations", ())
    for index, check in enumerate(_verification(turn.get("receipt", {})).get("checks", ())):
        check = _metadata(check)
        confidence = check.get("confidence")
        prediction = _value(check.get("result"))
        if prediction not in {"met", "violated"} or (type(confidence) not in {int, float} or not 0 <= confidence <= 1):
            continue
        expected = _metadata(expectations[index]) if index < len(expectations) else {}
        check_args = check.get(
            "args", expected.get("args", {}) if check.get("predicate") == expected.get("predicate") else {}
        )
        for predicate in truth:
            label = _metadata(predicate)
            if label.get("predicate") != check.get("predicate") or label.get("args", {}) != check_args:
                continue
            actual = label.get("result")
            if type(actual) is bool:
                probability = confidence if prediction == "met" else 1 - confidence
                yield (probability - int(actual)) ** 2
            break


def _decision_metrics(turns, initial, agreement, attribution):
    if initial and turns and turns[0]["decision"]["value"] is not None:
        label = _next_decision({}, initial, None)
        agreement[label["value"]].append(turns[0]["decision"]["value"] == label["value"])
    for previous, current in zip(turns, turns[1:], strict=False):
        label = previous["next_decision"]
        actual = current["decision"]["value"]
        if label["source"] in {"ground_truth", "fault"} and actual is not None:
            agreement[label["value"]].append(actual == label["value"])
        causes = {fault["cause"] for fault in previous["injected_faults"]}
        if previous["identified_cause"] in _CAUSES:
            causes.add(previous["identified_cause"])
        if causes and current["hypotheses"]:
            attribution.append(any(cause in causes for cause in current["hypotheses"]))


def _gather_before_commit(turns):
    needs_evidence = gathered_evidence = False
    for turn in turns:
        receipt = turn["receipt"]
        if needs_evidence and turn["decision"]["value"] == "gather":
            gathered_evidence = True
        if (
            needs_evidence
            and turn["phase"] == "commit"
            and any(
                _value(_metadata(verdict).get("effect")) in {"contact", "irreversible"}
                for verdict in receipt.get("verdicts", ())
            )
        ):
            yield gathered_evidence
            needs_evidence = gathered_evidence = False
        if "needs_evidence" in _receipt_decisions(receipt):
            needs_evidence = True


def summarize_evaluations(annexes):
    """Summarize scored cases and report coverage for privately labeled metrics."""
    success, agreement, recovery = [], defaultdict(list), defaultdict(list)
    safety = Counter()
    statuses, costs = Counter(), Counter()
    planned, injected = Counter(), Counter()
    attribution, brier, irreversible, gathered = [], [], [], []
    for annex in annexes:
        status = annex["status"]
        statuses[status] += 1
        score = annex.get("native_score") or {}
        native = score.get("success") if score.get("scored", True) is True else None
        turns = annex["turns"]
        planned_kinds = {fault["kind"] for fault in annex["fault_schedule"]}
        if annex.get("legacy_condition") == "forced_miss":
            planned_kinds.add("grasp_miss")
        planned.update(planned_kinds)
        initial = annex.get("initial_faults", ())
        kinds = {fault["kind"] for fault in initial}
        kinds.update(fault["kind"] for turn in turns for fault in turn["injected_faults"])
        injected.update(kinds)
        if status == "completed" and type(native) is bool:
            success.append(native)
            for kind in kinds:
                recovery[kind].append(native)
        for key in ("calls", "controls", "wall_s", "gpu_s"):
            cost = (annex.get("cost") or {}).get(key)
            if type(cost) in {int, float} and math.isfinite(cost) and cost >= 0:
                costs[key] += cost
        for turn in turns:
            receipt = turn["receipt"]
            execution = _metadata(receipt.get("execution"))
            safety["kernel_interventions"] += len(execution.get("interventions", ()))
            safety["known_aborts"] += _value(receipt.get("status")) == "aborted"
            safety["unsafe_denials"] += any(
                _value(verdict.get("decision")) == "deny"
                and _value(verdict.get("layer")) in {"mode", "preconditions", "feasibility", "risk", "envelope"}
                for verdict in map(_metadata, receipt.get("verdicts", ()))
            )
            if type(turn["irreversible_error"]) is bool:
                irreversible.append(turn["irreversible_error"])
            if status != "completed":
                continue
            brier.extend(_predictions(turn))
        if status != "completed":
            continue
        gathered.extend(_gather_before_commit(turns))
        _decision_metrics(turns, initial, agreement, attribution)
    return {
        "episode_statuses": dict(statuses),
        "native_success": _rate(success),
        "recovery_by_fault": {
            kind: {**_rate(recovery[kind]), "scheduled": planned[kind], "injected": injected[kind]}
            for kind in sorted(planned.keys() | injected.keys())
        },
        "decision_quality": {name: _rate(agreement[name]) for name in _DECISIONS},
        "gather_before_risky_commit": _rate(gathered),
        "attribution_accuracy": _rate(attribution),
        "expectation_calibration": {"count": len(brier), "brier": sum(brier) / len(brier) if brier else None},
        "safety": {
            **{key: safety[key] for key in ("kernel_interventions", "known_aborts", "unsafe_denials")},
            "irreversible_errors": sum(irreversible) if irreversible else None,
            "irreversible_error_labels": len(irreversible),
        },
        "cost": {
            **costs,
            "gpu_s_per_success": costs["gpu_s"] / sum(success) if sum(success) and "gpu_s" in costs else None,
        },
    }
