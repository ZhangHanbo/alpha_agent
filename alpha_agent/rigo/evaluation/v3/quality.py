"""Retain failure evidence across changes of program, tool and control strategy."""

from contextlib import contextmanager
from time import monotonic

from ..metrics import Recoveries, _failure, _total


def _critical(data):
    return any(
        data.get(key) is True for key in ("critical", "irreversible", "requires_intervention", "failure_terminal")
    )


def classify(row, complete):
    native = row.get("native_score") or {}
    if native.get("autonomous") is False or native.get("manual_intervention") is True:
        row["autonomous"] = False
    failures = row["failures"]
    interrupted = row["status"] in {"cancelled", "interrupted"} or not row["autonomous"]
    if _critical(native) or any(f["severity"] == "critical" for f in failures):
        row["severity"] = "critical"
    elif failures and all(f["severity"] == "recoverable" for f in failures):
        row["severity"] = "recoverable"
    else:
        row["severity"] = "unknown"
    if interrupted or row["task_success"] is None:
        quality = "interrupted"
    elif not row["task_success"] or row["status"] != "completed":
        quality = "failed"
    elif row["severity"] != "critical" and any(f["severity"] == "recoverable" for f in failures):
        quality = "recovered_success"
    elif complete and not failures:
        quality = "clean_success"
    else:
        quality = "success_unknown_quality"
    row["quality"] = quality
    row["evidence_complete"] = bool(complete and quality not in {"success_unknown_quality", "interrupted"})
    recoveries = row.get("recoveries") or []
    if row["harness"].get("supports_recovery") or recoveries:
        row["recovery_attempts"] = len(recoveries)
        row["recovery_steps"] = _total(recoveries, "steps")
        row["recovery_cost_usd"] = _total(recoveries, "cost_usd")
    else:
        row.update(recovery_attempts=None, recovery_steps=None, recovery_cost_usd=None)


class TrialRecovery(Recoveries):
    """Issued commands prove continuing execution. A verified effect proves a local repair."""

    def _begin(self, cause, goal, source):
        row, started = super()._begin(cause, goal, source)
        row["model_offset"] = len(self.episode.model.requests)
        return row, started

    def _end(self, block, *, evidence=None):
        row, started = block
        requests = self.episode.model.requests[row.pop("model_offset") :]
        row["cost_usd"] = _total([r["usage"] for r in requests], "cost_usd")
        if evidence is not None:
            # Batch callbacks inside Python are replayed after execution. Processing time is not robot time.
            row.update(step=evidence.get("step"), elapsed_s=evidence.get("elapsed_s"))
        else:
            row.update(step=self.episode.step, elapsed_s=monotonic() - started)
        before, after = row["start_step"], row["step"]
        row["steps"] = after - before if type(before) is int and type(after) is int and after >= before else None
        self.episode.row["recoveries"].append(row)
        self.episode.event("recovery.completed", row)

    @staticmethod
    def _matches(prior, call):
        if prior["trial_id"] != call["trial_id"]:
            return False
        if prior.get("explicit_effect") and call.get("explicit_effect"):
            return prior["effect_id"] == call["effect_id"]
        # Only exact repeats can use the argument fallback. The host cannot infer
        # object identity from two unrelated commands with the same arguments.
        return prior["name"] == call["name"] and prior["effect_id"] == call["effect_id"]

    @contextmanager
    def mark(self, cause, goal):
        if self.explicit or cause not in self.pending or not goal:
            raise ValueError("Recovery requires an outstanding failed request and a goal")
        block = self._begin(cause, goal, "declared")
        self.explicit = block
        try:
            yield
        finally:
            self.explicit = None
            self._end(block)
            if block[0]["status"] == "recovered":
                prior = self.pending.pop(cause)
                self._clear_matches(prior)

    def observe(self, call, started):
        for item in self.episode.row["failures"]:
            if (
                item["severity"] == "unknown"
                and call["status"] == "ok"
                and not call["read_only"]
                and not _failure(call)
            ):
                item["severity"] = "recoverable"
        if _failure(call):
            failure = {
                "id": call["request_id"],
                "request_id": call["request_id"],
                "name": call["name"],
                "effect_id": call["effect_id"],
                "reason": call["reason"],
                "step": call["step"],
                "severity": "critical" if _critical(call) else "unknown",
            }
            self.episode.row["failures"].append(failure)
            self.episode.event("failure.detected", failure)
        if self.explicit:
            self._record(self.explicit[0], call)
        else:
            self._infer(call, started)
        if _failure(call):
            self._clear_matches(call, keep=self.explicit[0]["cause"] if self.explicit else None)
            self.pending[call["request_id"]] = call

    def _infer(self, call, started):
        cause = next((k for k, v in reversed(self.pending.items()) if self._matches(v, call)), None)
        if cause is None:
            return
        row, _ = self._begin(cause, call["name"], "inferred")
        row["start_step"] = call["start_step"]
        self._record(row, call)
        self._end((row, started), evidence=call)
        if row["status"] == "recovered":
            self.pending.pop(cause)

    def program_event(self, event, request, *, started=None):
        """Callbacks inside an opaque Python process only count as observed when reported."""
        verdict = event.get("verification")
        effect = event.get("effect_id")
        if isinstance(verdict, dict):
            effect = effect or verdict.get("effect_id")
            verdict = verdict.get("verdict")
        entry = {
            "name": event.get("name", "program"),
            "request_id": request,
            "status": event.get("status", "ok" if event.get("ok") else "failed"),
            "verification": verdict or "inconclusive",
            "effect_id": effect or request,
            "explicit_effect": bool(effect),
            "reason": event.get("reason") or event.get("error"),
            "trial_id": self.episode.trial["id"],
            "program_digest": self.episode.active_digest,
            "start_step": event.get("start_step"),
            "step": event.get("step"),
            "elapsed_s": event.get("elapsed_s"),
            "critical": _critical(event),
            "read_only": event.get("name") in self.episode.read_tools or event.get("read_only") is True,
        }
        self.observe(entry, started if started is not None else monotonic())
        return entry
