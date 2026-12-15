"""Checks and state helpers shared by SFT and GRPO."""

import math
from pathlib import Path
import time


def _steps(value):
    if type(value) is not int or value < 1:
        raise ValueError("Training steps must be a positive integer")
    return value


def _optimizer(policy, learning_rate):
    import torch

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive")
    parameters = [parameter for parameter in policy.model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The loaded policy has no trainable LoRA parameters")
    return torch.optim.AdamW(parameters, lr=learning_rate)


def _run_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def _cost(policy, started):
    elapsed = time.monotonic() - started
    result = {"elapsed_s": elapsed, "device": policy.config.device}
    if str(policy.config.device).startswith("cuda"):
        import torch

        result.update(
            gpu_seconds=elapsed,
            gpu_type=torch.cuda.get_device_name(policy.config.device),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(policy.config.device),
        )
    return result
