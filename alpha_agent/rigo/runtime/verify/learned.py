"""Host-owned applicability gate for learned tools, configured with the frozen provider."""

from math import isfinite
from time import time

import numpy as np

from ...contracts import Verdict


class LearnedGate:
    def __init__(self, profile):
        provider = profile.get("providers", {}).get("vla", {}) if isinstance(profile, dict) else {}
        options = provider.get("ood", {})
        if not isinstance(options, dict) or options.keys() - {"mode", "cameras", "max_age_ms", "state_bounds"}:
            raise ValueError("Invalid vla.ood settings")
        self.mode = options.get("mode", "advisory")
        if self.mode not in ("advisory", "blocking"):
            raise ValueError("vla.ood.mode must be advisory or blocking")
        self.cameras = options.get("cameras", [])
        if not isinstance(self.cameras, list) or any(not isinstance(s, str) or not s for s in self.cameras):
            raise ValueError("vla.ood.cameras must be a list of camera IDs")
        self.age = options.get("max_age_ms")
        if self.age is not None and (type(self.age) not in (int, float) or not isfinite(self.age) or self.age <= 0):
            raise ValueError("Invalid observation age limit")
        self.bounds = None
        if "state_bounds" in options:
            bounds = np.asarray(options["state_bounds"], dtype=float)
            if (
                bounds.ndim != 2
                or bounds.shape[1] != 2
                or not len(bounds)
                or not np.isfinite(bounds).all()
                or (bounds[:, 0] > bounds[:, 1]).any()
            ):
                raise ValueError("Expected finite [min, max] pairs in vla.ood.state_bounds")
            self.bounds = bounds
        if self.mode == "blocking" and self.bounds is None:
            raise ValueError("A blocking OOD detector requires frozen state_bounds")

    def check(self, observation):
        # Missing inputs and stale frames are mandatory denials in both modes.
        frames = observation.get("cameras", {})
        names = self.cameras or list(frames)
        if not names:
            return Verdict("risk", "deny", "missing_policy_camera")
        for name in names:
            frame = frames.get(name, {})
            if frame.get("missing") or frame.get("rgb") is None:
                return Verdict("risk", "deny", "missing_policy_camera")
            if frame.get("stale"):
                return Verdict("risk", "deny", "stale_policy_camera")
            if self.age is not None:
                stamp = frame.get("timestamp_s", observation.get("timestamp_s"))
                if type(stamp) not in (int, float) or not 0 <= (time() - stamp) * 1000 <= self.age:
                    return Verdict("risk", "deny", "stale_policy_camera")
        state = np.asarray(observation["proprio"], dtype=float)
        if state.ndim != 1 or not state.size or not np.isfinite(state).all():
            return Verdict("risk", "deny", "invalid_policy_state")
        if self.bounds is None:
            return None
        if len(state) != len(self.bounds):
            return Verdict("risk", "deny", "policy_state_shape_mismatch")
        outside = bool(((state < self.bounds[:, 0]) | (state > self.bounds[:, 1])).any())
        advisory = self.mode == "advisory"
        return Verdict(
            "risk",
            "deny" if outside and not advisory else "allow",
            "ood_outside" if outside else "ood_inside",
            advisory=advisory,
            risk=float(outside),
        )
