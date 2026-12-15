"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = ("RoboCasaAdapter", "CAMERAS", "MOTION", "CONTACT", "build", "native_registry", "_format_result")
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.backends.robocasa", _NAMES)
