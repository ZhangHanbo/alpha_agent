"""Grouped outcome optimization and durable rollout journals."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

from ..drivers.vlm.checkpoint import adapter_dir, load_policy
from ..core.jsonio import compact_json as _json, write_json_artifact as _write_json
from ..recording.sample_store import TraceStore
from ._training import _cost, _optimizer, _run_dir, _steps
from .checkpoints import restore_checkpoint as _restore, save_checkpoint as _checkpoint
from .metrics import RunMetrics
from .sample_replay import verify_sample


def group_advantages(rewards):
    """Group-relative population-standardized advantages, or None for a tie."""
    if len(rewards) < 2 or any(type(reward) is not bool for reward in rewards):
        raise ValueError("GRPO expects a group of at least two native Boolean outcomes")
    mean = sum(rewards) / len(rewards)
    standard_deviation = math.sqrt(mean * (1.0 - mean))
    if not standard_deviation:
        return None
    return [(float(reward) - mean) / standard_deviation for reward in rewards]


def _recorded_turns(outcome):
    return [
        {"observation_id": turn["observation"].get("id"), "call": turn["call"], "receipt": turn["receipt"]}
        for turn in outcome.get("history", ())
    ]


def _episode_evidence(outcome, seed, samples):
    return {
        "seed": seed,
        "status": outcome["status"],
        "score": outcome.get("score"),
        "reason": outcome.get("reason"),
        "error": outcome.get("error"),
        "elapsed_s": outcome.get("elapsed_s"),
        "controls": outcome.get("controls"),
        "turns": _recorded_turns(outcome),
        "samples": list(samples),
        **{
            key: outcome[key]
            for key in (
                "attempts",
                "bundle",
                "bundle_run",
                "case_identity_sha256",
                "tool_profile_sha256",
                "embodiment_sha256",
                "backend_identity_sha256",
                "prompt_sha256",
                "reliability_sha256",
            )
            if key in outcome
        },
    }


def collect_group(rollout, batch_rollout, position, case, policy, seeds, store):
    if batch_rollout is not None:
        outcomes = batch_rollout(position, case, policy, seeds, store)
        return [
            _episode_evidence(outcome, seed, outcome["samples"]) for outcome, seed in zip(outcomes, seeds, strict=True)
        ]
    episodes = []
    for seed in seeds:
        policy.reset(seed)
        outcome = rollout(case, policy, seed)
        episodes.append(_episode_evidence(outcome, seed, policy.samples))
    return episodes


def _recovered_sample_pair(episode):
    failed_revision = None
    failed_index = None
    for index, turn in enumerate(episode["turns"]):
        if not isinstance(turn["call"], dict) or turn["call"].get("tool") != "grasp":
            continue
        receipt = turn["receipt"]
        controls = receipt.get("execution", receipt)["controls"]
        if failed_revision is not None and failed_revision == turn["observation_id"] and controls > 0:
            first, second = (episode["samples"][entry] for entry in (failed_index, index))
            if any(image["observation_id"] == failed_revision for image in second["images"]):
                return first, second
        if receipt.get("reason") == "grasp_not_verified" and controls > 0:
            failed_revision = receipt["observation_id"]
            failed_index = index
    return None


def _grpo_episode(policy, optimizer, samples, advantage, store, group_size, *, clip=0.2, beta=0.01):
    import torch

    count = sum(len(sample["response_tokens"]) for sample in samples)
    if not count:
        raise ValueError("A GRPO rollout contains no sampled assistant tokens")
    value = 0.0
    for sample in samples:
        inputs = store.read_inputs(sample["inputs"])
        tokens = sample["response_tokens"]
        policy.model.set_adapter("reference")
        policy.model.eval()
        try:
            with torch.no_grad():
                ref = policy.response_logprobs(inputs, tokens)
        finally:
            policy.model.set_adapter("default")
        policy.model.train()
        try:
            current = policy.response_logprobs(inputs, tokens)
            old = current.new_tensor(sample["sampled_logprobs"])
            ratio = (current - old).exp()
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
            delta = ref - current
            loss = (-surrogate + beta * (delta.expm1() - delta)).sum() / (count * group_size)
            if not bool(loss.isfinite()):
                raise ValueError("GRPO produced a nonfinite loss")
            loss.backward()
            value += float(loss.detach())
        finally:
            policy.model.eval()
    return value


def update_policy(policy, optimizer, episodes, advantages, store, group_size, *, replay_tolerance, clip, beta):
    """Apply one mixed group's replay-verified gradient update."""
    import torch

    learn_started = time.monotonic()
    errors = [
        verify_sample(policy, sample, store, atol=replay_tolerance)
        for episode in episodes
        for sample in episode["samples"]
    ]
    optimizer.zero_grad(set_to_none=True)
    loss = sum(
        _grpo_episode(policy, optimizer, episode["samples"], advantage, store, group_size, clip=clip, beta=beta)
        for episode, advantage in zip(episodes, advantages, strict=True)
    )
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not bool(gradient_norm > 0):
        raise ValueError("GRPO produced no policy gradient")
    optimizer.step()
    return {
        "loss": loss,
        "gradient_norm": float(gradient_norm),
        "max_replay_error": max(errors),
        "elapsed_s": time.monotonic() - learn_started,
    }


def commit_checkpoint(
    output,
    group_path,
    evidence,
    metrics,
    policy,
    optimizer,
    progress,
    setup,
    *,
    checkpoint,
    actor_revision,
    durable,
    steps,
    save_every,
):
    """Journal an update before publishing its checkpoint and terminal record."""
    if durable:
        _write_json(group_path, {**evidence, **metrics, "update": "prepared", "next_step": progress["step"]})
    if durable or progress["step"] % save_every == 0 or progress["step"] == steps:
        checkpoint = _checkpoint(output, policy, optimizer, progress, setup)
        actor_revision = sha256((checkpoint / "checkpoint.json").read_bytes()).hexdigest()
    _write_json(group_path, {**evidence, **metrics, "update": "completed"})
    return checkpoint, actor_revision


def _validate_options(cases, rollout, batch_rollout, group_size, max_groups, save_every, replay_tolerance, clip, beta):
    _steps(max_groups)
    _steps(save_every)
    if type(group_size) is not int or group_size < 2 or not cases:
        raise ValueError("GRPO requires training cases and a group size of at least two")
    if (rollout is None) == (batch_rollout is None):
        raise ValueError("GRPO requires exactly one rollout implementation")
    if not math.isfinite(replay_tolerance) or replay_tolerance < 0:
        raise ValueError("Replay tolerance must be finite and nonnegative")
    if not math.isfinite(clip) or clip <= 0 or not math.isfinite(beta) or beta < 0:
        raise ValueError("GRPO clip must be positive and beta must be nonnegative")


@dataclass(frozen=True)
class _GroupOptions:
    rollout: Callable | None
    batch_rollout: Callable | None
    steps: int
    max_groups: int
    seed: int
    group_size: int
    replay_tolerance: float
    require_recovery_replay: bool
    clip: float
    beta: float
    save_every: int


def _verify_recovery(options, policy, episodes, store, progress, evidence):
    if not options.require_recovery_replay or progress.get("recovery_verified"):
        return True
    pairs = (_recovered_sample_pair(episode) for episode in episodes if episode["score"].get("forced_miss"))
    pair = next((pair for pair in pairs if pair is not None), None)
    if pair is None:
        return False
    error = max(verify_sample(policy, sample, store, atol=options.replay_tolerance) for sample in pair)
    evidence["recovery_replay"] = {"max_replay_error": error}
    progress["recovery_verified"] = True
    return True


def _run_groups(options, case_order, policy, optimizer, progress, setup, output, store, checkpoint, run_metrics):
    actor_revision = (
        sha256((checkpoint / "checkpoint.json").read_bytes()).hexdigest() if checkpoint else setup["reference"]
    )
    mixed_groups = 0
    incomplete_groups = 0
    for _ in range(options.max_groups):
        position = progress["position"]
        case = case_order[position % len(case_order)]
        policy.identity["actor_step"] = progress["step"]
        if options.batch_rollout is not None:
            policy.identity["checkpoint"] = actor_revision
        policy.model.eval()
        seeds = [
            int.from_bytes(sha256(f"{options.seed}:{position}:{member}".encode()).digest()[:8], "big")
            for member in range(options.group_size)
        ]
        rollout_started = time.monotonic()
        episodes = collect_group(options.rollout, options.batch_rollout, position, case, policy, seeds, store)
        group_path = output / f"group-{position:06d}.json"
        completed = sum(episode["status"] == "completed" for episode in episodes)
        group_metrics = {
            "rollout_s": time.monotonic() - rollout_started,
            "completed_members": completed,
            "controls": sum(episode.get("controls") or 0 for episode in episodes),
        }
        evidence = {"case": case, "episodes": episodes, "actor_step": progress["step"], **group_metrics}
        _write_json(group_path, evidence)
        progress["position"] += 1
        if completed != options.group_size:
            incomplete_groups += 1
            _write_json(group_path, {**evidence, "update": "incomplete"})
            run_metrics.record("group", step=progress["step"], position=position, status="incomplete", **group_metrics)
            if options.batch_rollout is None:
                raise RuntimeError(f"Incomplete GRPO group at {group_path}")
            continue
        rewards = [episode["score"]["success"] for episode in episodes]
        advantages = group_advantages(rewards)
        mixed_groups += int(advantages is not None)
        group_metrics["reward_mean"] = sum(rewards) / options.group_size
        if not _verify_recovery(options, policy, episodes, store, progress, evidence):
            _write_json(group_path, {**evidence, "update": "waiting_for_recovery_replay"})
            run_metrics.record(
                "group", step=progress["step"], position=position, status="waiting_for_recovery_replay", **group_metrics
            )
            continue
        if advantages is None:
            _write_json(group_path, {**evidence, "update": "zero_variance"})
            run_metrics.record(
                "group", step=progress["step"], position=position, status="zero_variance", **group_metrics
            )
            continue
        run_metrics.record("group", step=progress["step"], position=position, status="mixed", **group_metrics)
        metrics = update_policy(
            policy,
            optimizer,
            episodes,
            advantages,
            store,
            options.group_size,
            replay_tolerance=options.replay_tolerance,
            clip=options.clip,
            beta=options.beta,
        )
        progress["step"] += 1
        checkpoint, actor_revision = commit_checkpoint(
            output,
            group_path,
            evidence,
            metrics,
            policy,
            optimizer,
            progress,
            setup,
            checkpoint=checkpoint,
            actor_revision=actor_revision,
            durable=options.batch_rollout is not None,
            steps=options.steps,
            save_every=options.save_every,
        )
        run_metrics.record("optimizer", step=progress["step"], position=position, **metrics)
        if progress["step"] == options.steps:
            break
    return checkpoint, mixed_groups, incomplete_groups


def _training_status(progress, options, incomplete_groups):
    if incomplete_groups == options.max_groups:
        return "incomplete_rollout_groups"
    if options.require_recovery_replay and not progress.get("recovery_verified"):
        return "missing_recovery_replay"
    return "completed" if progress["step"] == options.steps else "insufficient_mixed_reward_groups"


def train_grpo(
    model_config,
    sft_checkpoint,
    cases,
    rollout,
    output,
    *,
    steps=1,
    group_size=4,
    max_groups=8,
    learning_rate=5e-6,
    seed=0,
    replay_tolerance=0.05,
    resume=None,
    rollout_identity=None,
    require_recovery_replay=False,
    save_every=1,
    clip=0.2,
    beta=0.01,
    batch_rollout=None,
    protocol=None,
):
    """Optimize completed groups collected by a legacy callback or a hosted rollout coordinator."""
    _steps(steps)
    started = time.monotonic()
    _validate_options(cases, rollout, batch_rollout, group_size, max_groups, save_every, replay_tolerance, clip, beta)
    sft_checkpoint = Path(sft_checkpoint)
    sft = (sft_checkpoint / "checkpoint.json").read_bytes()
    if json.loads(sft)["run"]["stage"] != "sft":
        raise ValueError("GRPO requires an Alpha Agent SFT reference checkpoint")
    policy = load_policy(model_config, resume or sft_checkpoint, trainable=True, seed=seed)
    reference, _ = adapter_dir(sft_checkpoint)
    policy.model.load_adapter(reference, adapter_name="reference", is_trainable=False)
    policy.model.set_adapter("default")
    optimizer = _optimizer(policy, learning_rate)
    setup = {
        "stage": "grpo",
        "config": policy.identity["config"],
        "reference": sha256(sft).hexdigest(),
        "cases": sha256(_json(cases).encode()).hexdigest(),
        "seed": seed,
        "lr": learning_rate,
        "group_size": group_size,
        "replay_tolerance": replay_tolerance,
        "clip": clip,
        "beta": beta,
        "rollout_identity": rollout_identity,
        "runtime": policy.identity.get("runtime"),
        "require_recovery_replay": require_recovery_replay,
    }
    progress = _restore(resume, policy, optimizer, setup)
    if progress["step"] >= steps:
        raise ValueError("GRPO target steps must exceed the restored step")
    output = _run_dir(output)
    _write_json(output / "run.json", setup)
    if protocol is not None:
        _write_json(output / "protocol.json", protocol)
    store = TraceStore(output / "trace")
    policy.store = store
    positions = random.Random(seed)
    case_order = list(cases)
    positions.shuffle(case_order)
    with RunMetrics(output, "grpo", resume=resume) as run_metrics:
        checkpoint = Path(resume) if resume else None
        options = _GroupOptions(
            rollout,
            batch_rollout,
            steps,
            max_groups,
            seed,
            group_size,
            replay_tolerance,
            require_recovery_replay,
            clip,
            beta,
            save_every,
        )
        checkpoint, mixed_groups, incomplete_groups = _run_groups(
            options, case_order, policy, optimizer, progress, setup, output, store, checkpoint, run_metrics
        )
        status = _training_status(progress, options, incomplete_groups)
        result = {
            "status": status,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "mixed_groups": mixed_groups,
            "incomplete_groups": incomplete_groups,
            **progress,
            **_cost(policy, started),
        }
        _write_json(output / "summary.json", result)
        run_metrics.finish(result)
        return result
