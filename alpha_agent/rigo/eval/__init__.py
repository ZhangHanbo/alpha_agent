"""Rigo's simulator cases, private evaluator annex, and benchmark metrics."""

from importlib import import_module


_EXPORTS = {
    "EvaluatorAnnex": ".annex", "summarize_evaluations": ".annex",
    "FaultAdapter": ".faults", "fault_cases_for": ".faults", "fault_schedule_digest": ".faults",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)
