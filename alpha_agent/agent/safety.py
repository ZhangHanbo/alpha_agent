"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = ("SafetyPolicy",)
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.runtime.verify.workspace", _NAMES)
