"""Response-only LoRA supervised fine-tuning."""

import random
import time

from ..drivers.vlm.checkpoint import load_policy
from ..drivers.vlm.model import primary_eos_token_id
from ..drivers.vlm.parsing import format_sft_target, prompt_opens_thinking
from ..core.jsonio import write_json_artifact as _write_json
from ._training import _cost, _optimizer, _run_dir, _steps
from .checkpoints import restore_checkpoint as _restore, save_checkpoint as _checkpoint
from .dataset import read_demonstrations as _read_demonstrations, unpack_observation as _unpack_observation
from .metrics import RunMetrics


def train_sft(
    model_config,
    demonstrations_dir,
    output,
    *,
    steps=1,
    learning_rate=2e-5,
    seed=0,
    resume=None,
    grad_accum=1,
    save_every=1,
):
    """Fit only the assistant's response tokens. ``steps`` includes restored steps."""
    import torch

    _steps(steps)
    _steps(grad_accum)
    _steps(save_every)
    started = time.monotonic()
    episodes, digest, store = _read_demonstrations(demonstrations_dir)
    contexts = getattr(episodes, "context_counts", (0,) * len(episodes.turn_counts))
    locations = [
        (episode, turn)
        for episode, (start, count) in enumerate(zip(contexts, episodes.turn_counts, strict=True))
        for turn in range(start, count)
    ]
    random.Random(seed).shuffle(locations)
    policy = load_policy(model_config, resume, trainable=True, seed=seed)
    optimizer = _optimizer(policy, learning_rate)
    run = {
        "stage": "sft",
        "config": policy.identity["config"],
        "data": digest,
        "seed": seed,
        "lr": learning_rate,
        "grad_accum": grad_accum,
        "runtime": policy.identity.get("runtime"),
    }
    progress = _restore(resume, policy, optimizer, run)
    if progress["step"] >= steps:
        raise ValueError("SFT target steps must exceed the restored step")
    output = _run_dir(output)
    _write_json(output / "run.json", run)
    with RunMetrics(output, "sft", resume=resume) as run_metrics:
        checkpoint = None
        while progress["step"] < steps:
            step_started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            policy.model.train()
            try:
                for _ in range(grad_accum):
                    episode, index = locations[progress["position"] % len(locations)]
                    turns = episodes[episode]
                    retained = max(policy.config.receipt_history, policy.config.image_history - 1)
                    history = [
                        {**earlier, "observation": _unpack_observation(earlier["observation"], store)}
                        for earlier in turns[max(0, index - retained) : index]
                    ]
                    turn = turns[index]
                    observation = _unpack_observation(turn["observation"], store)
                    rendered, inputs, _ = policy.prompt(observation, turn["tools"], history)
                    tokenizer = policy.processor.tokenizer
                    target = format_sft_target(
                        turn,
                        prompt_opened_thinking=prompt_opens_thinking(rendered),
                        enable_thinking=policy.config.enable_thinking,
                    )
                    response = tokenizer.encode(target, add_special_tokens=False)
                    eos_id = primary_eos_token_id(tokenizer, policy.model)
                    if eos_id is not None:
                        response.append(eos_id)
                    if not response or len(response) > policy.config.max_response_tokens:
                        raise ValueError("The demonstrated response exceeds the declared response budget or is empty")
                    logprobs = policy.response_logprobs(inputs, response)
                    loss = -logprobs.mean() / grad_accum
                    if not bool(loss.isfinite()):
                        raise ValueError("Training produced a nonfinite loss")
                    loss.backward()
                    step_loss += float(loss.detach())
                    progress["position"] += 1
            finally:
                policy.model.eval()
            parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            if not bool(gradient_norm > 0):
                optimizer.zero_grad(set_to_none=True)
                raise ValueError("Training produced no policy gradient")
            optimizer.step()
            metrics = {"loss": step_loss, "gradient_norm": float(gradient_norm)}
            progress["step"] += 1
            if progress["step"] % save_every == 0 or progress["step"] == steps:
                checkpoint = _checkpoint(output, policy, optimizer, progress, run)
            _write_json(output / f"step-{progress['step']:06d}.json", metrics)
            run_metrics.record("optimizer", **progress, **metrics, elapsed_s=time.monotonic() - step_started)
        result = {"status": "completed", "checkpoint": str(checkpoint), **progress, **_cost(policy, started)}
        _write_json(output / "summary.json", result)
        run_metrics.finish(result)
        return result
