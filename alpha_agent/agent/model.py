"""Compatibility imports for relocated Rigo symbols."""

from ..rigo.core.compat import moved


_DESTINATIONS = {
    "ModelConfig": "drivers.vlm.config",
    "VisionPolicy": "drivers.vlm.model",
    "TraceStore": "recording.sample_store",
    "POLICY_INTERFACE": "drivers.vlm.config",
    "QWEN_4B": "drivers.vlm.config",
    "QWEN_4B_REVISION": "drivers.vlm.config",
    "DEFAULT_LORA_TARGETS": "drivers.vlm.config",
    "QWEN35_LORA_TARGETS": "drivers.vlm.config",
    "adapter_dir": "drivers.vlm.checkpoint",
    "answer_for": "drivers.vlm.parsing",
    "eos_token_ids": "drivers.vlm.model",
    "format_sft_target": "drivers.vlm.parsing",
    "load_policy": "drivers.vlm.checkpoint",
    "parse_response": "drivers.vlm.parsing",
    "primary_eos_token_id": "drivers.vlm.model",
    "prompt_opens_thinking": "drivers.vlm.parsing",
    "split_thinking": "drivers.vlm.parsing",
}
__all__ = list(_DESTINATIONS)
_GETTERS = {
    name: moved(__name__, f"alpha_agent.rigo.{module}", (name,), stacklevel=3) for name, module in _DESTINATIONS.items()
}


def __getattr__(name):
    if name in _GETTERS:
        return _GETTERS[name](name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
