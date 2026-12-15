"""Episode-local cost and recovery evidence. Never infer recovery from a successful call alone."""

from collections.abc import Mapping
from contextlib import contextmanager
import math
from time import monotonic


def _total(rows, *names):
    total = 0
    for row in rows:
        value = next((row[key] for key in names if row.get(key) is not None), None)
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
            return None
        total += value
    return total


class MeteredModel:
    def __init__(self, model, episode):
        self._model = model
        self._episode = episode
        self.requests = []

    @property
    def identity(self):
        return self._model.identity

    def preflight(self):
        self._episode.check()
        return self._model.preflight()

    def complete(self, messages, **kwargs):
        episode = self._episode
        episode.check()
        started = monotonic()
        record = {"usage": {}, "debugging": episode.debugging_now}
        self.requests.append(record)
        try:
            response = self._model.complete(messages, **kwargs)
            usage = response.get("usage") if isinstance(response, Mapping) else getattr(response, "usage", None)
            if isinstance(usage, Mapping):
                record["usage"] = dict(usage)
                if isinstance(response, Mapping):
                    record["model"] = response.get("model")
                    if response.get("cost") is not None:
                        record["usage"].setdefault("cost_usd", response["cost"])
            return response
        finally:
            record["elapsed_s"] = monotonic() - started
            episode.event(
                "model.completed",
                {
                    "duration_s": record["elapsed_s"],
                    "debugging": record["debugging"],
                    "usage": record["usage"],
                    "model": record.get("model"),
                },
            )
            episode.check()

    def metrics(self):
        usage = [r["usage"] for r in self.requests]
        return {
            "model_calls": len(usage),
            "model_latency_s": _total(self.requests, "elapsed_s"),
            "input_tokens": _total(usage, "input_tokens", "prompt_tokens"),
            "output_tokens": _total(usage, "output_tokens", "completion_tokens"),
            "gpu_s": _total(usage, "gpu_s"),
            "cost_usd": _total(usage, "cost_usd"),
        }


def _failure(tool):
    return tool["status"] in {"failed", "aborted", "rejected", "error"} or tool["verification"] == "violated"


def _effect(tool):
    return not tool["read_only"] and tool["status"] == "ok" and tool["verification"] == "met"


class Recoveries:
    """A retry stays linked to its failed request across intervening observations."""

    def __init__(self, episode):
        self.episode = episode
        self.pending = {}
        self.explicit = None

    def _begin(self, cause, goal, source):
        row = {
            "cause": cause,
            "goal": goal,
            "source": source,
            "status": "inconclusive",
            "trial_id": self.episode.trial["id"],
            "program_digest": self.episode.active_digest,
            "effect_id": self.pending[cause]["effect_id"],
            "start_step": self.episode.step,
            "requests": [],
        }
        self.episode.event("recovery.started", row)
        return row, monotonic()

    def _end(self, block):
        row, started = block
        row.update(step=self.episode.step, elapsed_s=monotonic() - started)
        self.episode.row["recoveries"].append(row)
        self.episode.event("recovery.completed", row)

    @contextmanager
    def mark(self, cause, goal):
        if not self.episode.spec.get("supports_recovery"):
            raise ValueError("This harness does not declare recovery")
        if self.explicit is not None or cause not in self.pending or not goal:
            raise ValueError("Recovery requires an outstanding failed request and a goal")
        block = self._begin(cause, goal, "declared")
        self.explicit = block
        prior = self.pending[cause]
        try:
            yield
        finally:
            self.explicit = None
            self._end(block)
            if block[0]["status"] != "inconclusive":
                self.pending.pop(cause, None)
                if block[0]["status"] == "recovered":
                    self._clear_matches(prior)

    def _record(self, row, call):
        row["requests"].append(call["request_id"])
        prior = self.pending[row["cause"]]
        # A different verified action (e.g. opening the gripper) is no evidence of grasp.
        if self._matches(prior, call):
            if _effect(call):
                row["status"] = "recovered"
            elif _failure(call):
                row["status"] = "failed"

    @staticmethod
    def _matches(prior, call):
        return all(prior[k] == call[k] for k in ("trial_id", "program_digest", "name", "effect_id"))

    def _clear_matches(self, call, *, keep=None):
        for key, pending in list(self.pending.items()):
            if key != keep and self._matches(pending, call):
                del self.pending[key]

    def observe(self, call, started):
        if not self.episode.spec.get("supports_recovery"):
            return
        if self.explicit:
            self._record(self.explicit[0], call)
        else:
            cause = next(
                (k for k, value in reversed(self.pending.items()) if self._matches(value, call)),
                None,
            )
            if cause is not None:
                row, _ = self._begin(cause, call["name"], "inferred")
                row["start_step"] = call["start_step"]
                self._record(row, call)
                self._end((row, started))
                if row["status"] == "recovered":
                    self.pending.pop(cause)
        if _failure(call):
            self._clear_matches(call, keep=self.explicit[0]["cause"] if self.explicit else None)
            self.pending[call["request_id"]] = call
