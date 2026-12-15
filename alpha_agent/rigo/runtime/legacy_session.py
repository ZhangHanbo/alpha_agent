"""Shared episode state for local policies and external tool clients."""

import threading
import time

from .dispatcher import Dispatcher


def _score(adapter):
    score = adapter.score()
    if any(type(score.get(key)) is not bool for key in ("success", "terminated", "truncated")):
        raise RuntimeError("Adapter must report Boolean success, terminated and truncated")
    return score


class EpisodeSession:
    """Own a single reset, command stream, public observation, and terminal result."""

    def __init__(
        self,
        adapter,
        case,
        *,
        profile="manipulation",
        max_controls=1600,
        max_calls=64,
        max_controls_per_call=400,
        segmenter=None,
        safety=None,
    ):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("The call budget must be a positive integer")
        self._dispatcher = Dispatcher(
            adapter,
            profile,
            max_controls=max_controls,
            max_controls_per_call=max_controls_per_call,
            segmenter=segmenter,
            safety=safety,
        )
        if "segment" in self._dispatcher.allowed and segmenter is None:
            raise ValueError("Resolved profile exposes segment but SAM3 was not started")
        self._adapter = adapter
        self._case_id = case["id"]
        self._max_calls = max_calls
        self._lock = threading.Lock()
        self._history = []
        self._reason = None
        self._error = None
        self._dispatcher.reset(case)
        self._score = _score(adapter)
        self._started = time.monotonic()
        self._check_boundary()

    @property
    def observation(self):
        return self._dispatcher.observation

    @property
    def tools(self):
        return self._dispatcher.tools

    @property
    def history(self):
        return self._history

    @property
    def controls(self):
        return self._dispatcher.controls

    @property
    def tool_profile_sha256(self):
        return self._dispatcher.resolved.digest

    @property
    def finished(self):
        return self._reason is not None

    @property
    def reason(self):
        return self._reason

    def _finalize(self, reason):
        self._elapsed = time.monotonic() - self._started
        self._reason = reason

    def _check_boundary(self):
        if self._score["terminated"] or self._score["truncated"] or self.controls >= self._dispatcher.max_controls:
            self._finalize("native_boundary")
        elif len(self._history) >= self._max_calls:
            self._finalize("call_budget")

    def _record(self, observation, call, receipt, sample):
        turn = {"observation": observation, "tools": self.tools, "call": call, "receipt": receipt}
        if sample is not None:
            turn["sample"] = sample
        self._history.append(turn)

    def dispatch(self, call, *, observation_id=None, sample=None):
        """Resolve a terminal receipt while serializing observation and control accounting."""
        with self._lock:
            observation = self.observation
            receipt, record = self._dispatcher._dispatch(
                call,
                observation_id=observation_id,
                boundary="episode_finished" if self.finished else None,
            )
            if not record:
                return receipt
            self._record(observation, call, receipt, sample)
            error = self._dispatcher.execution_error
            if error is not None:
                self._error = f"{type(error).__name__}: {error}"
                self._finalize(receipt["reason"])
                return receipt
            try:
                self._score = _score(self._adapter)
            except Exception as error:
                self._error = f"{type(error).__name__}: {error}"
                self._finalize("score_unavailable")
            else:
                self._check_boundary()
            return receipt

    def _result(self):
        if not self.finished:
            raise RuntimeError("Episode is still active")
        result = {
            "case_id": self._case_id,
            "status": "completed",
            "score": dict(self._score),
            "reason": self.reason,
            "controls": self.controls,
            "calls": len(self._history),
            "tool_profile_sha256": self.tool_profile_sha256,
            "elapsed_s": self._elapsed,
            "history": list(self._history),
        }
        if self._error is not None:
            result.update(status="infrastructure_error", error=self._error)
        return result

    def result(self):
        """Return the finalized episode result to its trusted owner."""
        with self._lock:
            return self._result()

    def finish(self, reason="policy_stop", *, sample=None, error=None):
        """Stop accepting new calls and retain the first terminal outcome."""
        with self._lock:
            if not self.finished:
                if sample is not None:
                    observation = self.observation
                    self._record(
                        observation,
                        None,
                        {
                            "status": "stopped",
                            "controls": 0,
                            "observation_id": observation["id"],
                        },
                        sample,
                    )
                if error is not None:
                    self._error = str(error)
                elif reason == "client_error":
                    self._error = "External agent client failed"
                self._finalize(reason)
            return self._result()
