"""Verify the exact sampled inputs and probabilities before a GRPO update."""

import math

from ..drivers.vlm.model import eos_token_ids
from ..core.images import rgb_image


def verify_sample(policy, sample, store, *, atol=0.05):
    """Verify saved visual preprocessing, sampled token sequence, and frozen-actor probabilities."""
    import torch

    if sample["policy"] != policy.identity:
        raise ValueError("Replay belongs to a different actor revision or runtime")
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("Replay tolerance must be finite and nonnegative")
    saved = store.read_inputs(sample["inputs"])
    images = [rgb_image(store.read_image(image["path"])) for image in sample["images"]]
    rebuilt = policy.processor(text=[sample["prompt"]], images=images or None, return_tensors="pt")
    if set(rebuilt) != set(saved) or any(not torch.equal(value, saved[key]) for key, value in rebuilt.items()):
        raise ValueError("Replay image/token preprocessing differs from the sampled inputs")
    response = sample["response_tokens"]
    if sample["prompt_tokens"] != saved["input_ids"][0].tolist() or sample["response_mask"] != [True] * len(response):
        raise ValueError("Replay token identifiers or response mask differ from the sampled sequence")
    eos_ids = eos_token_ids(policy.processor.tokenizer, policy.model)
    if not response:
        raise ValueError("Replay has no sampled response tokens")
    stop = "eos" if response[-1] in eos_ids else "max_response_tokens"
    if sample["stop"] != stop or (stop == "max_response_tokens" and len(response) != policy.config.max_response_tokens):
        raise ValueError("Replay stop boundary differs from the sampled response")
    policy.model.eval()
    with torch.no_grad():
        recomputed = policy.response_logprobs(saved, response)
    recorded = recomputed.new_tensor(sample["sampled_logprobs"])
    if recorded.shape != recomputed.shape or not bool(
        torch.isfinite(recorded).all() and torch.isfinite(recomputed).all()
    ):
        raise ValueError("Replay sampled/recomputed log probabilities have invalid shapes or values")
    difference = float((recomputed - recorded).abs().max())
    if difference > atol:
        raise ValueError(f"Replay log probabilities differ by {difference:.5g} (tolerance {atol:g})")
    return difference
