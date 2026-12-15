"""Shared validation and native reports for mobile manipulators."""

import numpy as np


def finite_vector(value, size):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {size} finite coordinates")
    return array


def format_result(status, controls, reason=None, **evidence):
    result = {"status": status, "controls": controls}
    if reason:
        result["reason"] = reason
    if evidence:
        result["evidence"] = evidence
    return result
