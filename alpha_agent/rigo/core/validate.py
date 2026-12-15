"""Numeric and mapping checks with explicit input domains."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any, cast


def finite_real(value: Any) -> bool:
    try:
        return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
    except OverflowError:
        return False


def finite_builtin(value: Any) -> bool:
    try:
        return type(value) in {int, float} and isfinite(value)
    except OverflowError:
        return False


def mapping(value: Any) -> Mapping[Any, Any]:
    return cast(Mapping[Any, Any], value) if isinstance(value, Mapping) else {}


def real_coordinates(values: Any, length: int) -> tuple[float, ...] | None:
    try:
        items = tuple(values)
    except TypeError:
        return None
    if len(items) == length and all(finite_real(item) for item in items):
        return tuple(map(float, items))
    return None
