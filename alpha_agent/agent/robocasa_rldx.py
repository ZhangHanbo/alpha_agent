"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_NAMES = (
    "RLDXProvider",
    "RPENT_REVISION",
    "RLDX_SOURCE_REVISION",
    "RLDX_CHECKPOINT_REVISION",
    "RLDX_BACKBONE_REVISION",
    "build",
)
__all__ = [name for name in _NAMES if not name.startswith("_")]
__getattr__ = moved(__name__, "alpha_agent.rigo.runtime.tools.providers.rldx", _NAMES)
