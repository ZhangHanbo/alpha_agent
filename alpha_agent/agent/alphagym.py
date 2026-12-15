"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = (
    "AlphaGym",
    "RelayTeacher",
    "ToolFailure",
    "PIN",
    "ARMS",
    "OVERHEAD",
    "build",
    "oracle_policy",
    "_pixel",
    "_points",
)
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.backends.alphagym.legacy_relay", _NAMES)
