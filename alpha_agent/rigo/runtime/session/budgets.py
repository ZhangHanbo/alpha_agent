"""Episode limits separate from dispatch and recording."""

from time import monotonic

from ..execution import ControlBudget
from .options import SessionLimits


class Budgets:
    def __init__(self, limits: SessionLimits) -> None:
        self.limits = limits
        self.control = ControlBudget(limits.max_controls, limits.max_controls_per_call)
        self.risk = limits.risk_budget
        self.started = monotonic()

    def remaining(self, *, calls: int, controls: int) -> dict[str, int | float]:
        return {
            "calls": max(0, self.limits.max_calls - calls),
            "controls": max(0, self.limits.max_controls - controls),
            "wall_s": max(0.0, self.limits.max_wall_s - (monotonic() - self.started)),
            "risk": self.risk,
        }
