"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = (
    "BehaviorAdapter",
    "WRAPPER",
    "build",
    "evaluate_native",
    "native_capabilities",
    "native_command",
    "native_identity",
    "_CAMERAS",
    "_array_for_msgpack",
    "_msgpack_numpy",
    "_native_identity",
)
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.backends.behavior", _NAMES)
