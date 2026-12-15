"""Model identity and supported runtime options for VLM policies."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re


QWEN_4B = "Qwen/Qwen3.5-4B"
QWEN_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
POLICY_INTERFACE = "robot-tool-json-v1"
DEFAULT_LORA_TARGETS = ("q_proj", "v_proj")
QWEN35_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_a",
    "in_proj_b",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_ATTN_IMPLEMENTATIONS = (None, "eager", "sdpa", "flash_attention_2")


def _lora_targets(value):
    if value == "qwen3_5":
        return QWEN35_LORA_TARGETS
    if isinstance(value, list | tuple):
        return tuple(value)
    raise ValueError("lora_target_modules must be a list of module names or 'qwen3_5'")


@dataclass(frozen=True)
class ModelConfig:
    source: str = QWEN_4B
    revision: str | None = QWEN_4B_REVISION
    subfolder: str = ""
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_response_tokens: int = 160
    max_prompt_tokens: int = 8192
    max_pixels: int = 262144
    image_history: int = 2
    camera_limit: int = 2
    receipt_history: int = 12
    local_files_only: bool = False
    enable_thinking: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS
    gradient_checkpointing: bool = False
    attn_implementation: str | None = None
    trust_remote_code: bool = False

    @classmethod
    def parse(cls, value=None):
        values = dict(value or {})
        if values.get("source", QWEN_4B) != QWEN_4B:
            values.setdefault("revision", None)
        if "lora_target_modules" in values:
            values["lora_target_modules"] = _lora_targets(values["lora_target_modules"])
        if "lora_dropout" in values and type(values["lora_dropout"]) is int:
            values["lora_dropout"] = float(values["lora_dropout"])
        config = cls(**values)
        if config.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported model dtype {config.dtype}")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.device):
            raise ValueError("The model device must be cpu or a CUDA device")
        subfolder = PurePosixPath(config.subfolder)
        if subfolder.is_absolute() or ".." in subfolder.parts:
            raise ValueError("Model subfolder must stay inside the pinned snapshot")
        for name in (
            "max_response_tokens",
            "max_prompt_tokens",
            "max_pixels",
            "image_history",
            "camera_limit",
            "receipt_history",
            "lora_r",
            "lora_alpha",
        ):
            if type(getattr(config, name)) is not int or getattr(config, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("local_files_only", "enable_thinking", "gradient_checkpointing", "trust_remote_code"):
            if type(getattr(config, name)) is not bool:
                raise ValueError(f"{name} must be a Boolean")
        if type(config.lora_dropout) is not float or not 0.0 <= config.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if (
            not config.lora_target_modules
            or any(type(name) is not str or not name for name in config.lora_target_modules)
            or len(set(config.lora_target_modules)) != len(config.lora_target_modules)
        ):
            raise ValueError("lora_target_modules must contain unique nonempty strings")
        if config.attn_implementation not in _ATTN_IMPLEMENTATIONS:
            raise ValueError(f"Unsupported attn_implementation {config.attn_implementation!r}")
        if not Path(config.source).is_dir() and not re.fullmatch(r"[0-9a-f]{40}", config.revision or ""):
            raise ValueError("A remote model needs a full checkpoint revision")
        return config
