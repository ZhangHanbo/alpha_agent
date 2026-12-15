"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_DESTINATIONS = {
    "group_advantages": "grpo",
    "train_grpo": "grpo",
    "train_sft": "sft",
    "verify_sample": "sample_replay",
    "write_demonstration": "dataset",
}
__all__ = list(_DESTINATIONS)
_GETTERS = {
    name: moved(__name__, f"alpha_agent.rigo.learn.{module}", (name,), stacklevel=3)
    for name, module in _DESTINATIONS.items()
}


def __getattr__(name):
    if name in _GETTERS:
        return _GETTERS[name](name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
