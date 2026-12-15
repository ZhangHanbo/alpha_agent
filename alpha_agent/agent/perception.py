"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = ("Sam3", "build")
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.runtime.tools.providers.sam3", _NAMES)
