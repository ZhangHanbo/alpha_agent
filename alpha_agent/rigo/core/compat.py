"""Lazy, warning-emitting re-exports for moved API symbols."""

from collections.abc import Callable, Iterable
from importlib import import_module
from typing import Any
from warnings import warn


def moved(old: str, new: str, names: Iterable[str], *, stacklevel: int = 2) -> Callable[[str], Any]:
    allowed = frozenset(names)
    cache: dict[str, Any] = {}

    def get(name: str) -> Any:
        if name not in allowed:
            raise AttributeError(f"module {old!r} has no attribute {name!r}")
        if name not in cache:
            warn(f"{old}.{name} moved to {new}.{name}", DeprecationWarning, stacklevel=stacklevel)
            cache[name] = getattr(import_module(new), name)
        return cache[name]

    return get
