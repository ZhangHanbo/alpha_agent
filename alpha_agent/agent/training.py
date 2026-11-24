"""Response-only LoRA SFT and online grouped outcome optimization."""

from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

from .model import TraceStore, _json, _rgb_image, adapter_dir, answer_for, load_policy


def _write_json(path, value, *, exclusive=False):
    with TemporaryDirectory(prefix=".record-", dir=path.parent) as work:
        pending = Path(work) / path.name
        pending.write_text(_json(value) + "\n")
        if exclusive:
            path.hardlink_to(pending)
        else:
            pending.replace(path)


def _pack_observation(observation, store):
    return {
        **{key: observation[key] for key in ("id", "instruction", "proprio", "robot", "focus_camera") if key in observation},
        "cameras": [
            {"name": name, "rgb": store.image(_rgb_image(camera["rgb"])), "frame": camera.get("frame")}
            for name, camera in observation.get("cameras", {}).items()
        ],
    }


def _unpack_observation(observation, store):
    return {
        **observation,
        "cameras": {
            camera["name"]: {"rgb": store.read_image(camera["rgb"]), "frame": camera["frame"]}
            for camera in observation["cameras"]
        },
    }


def write_demonstration(root, case_id, turns, *, tools=None):
    """Export one verified demonstration without the adapter's evaluator-only state."""
    root = Path(root)
    episodes = root / "demonstrations"
    episodes.mkdir(parents=True, exist_ok=True)
    store = TraceStore(root)
    episode = []
    for turn in turns:
        schema = turn.get("tools", tools)
        if schema is None:
            raise ValueError("SFT demonstrations require the exact policy tool schemas")
        receipt = turn.get("receipt")
        if receipt is not None:
            receipt = {
                key: receipt[key] for key in ("status", "controls", "reason", "evidence", "observation_id")
                if key in receipt
            }
        episode.append({
            "observation": _pack_observation(turn["observation"], store),
            "tools": list(schema),
            "response": answer_for(turn["call"]),
            "call": turn["call"],
            "receipt": receipt,
        })
    if not episode:
        raise ValueError("SFT demonstrations must contain at least one turn")
    if any(turn["tools"] != episode[0]["tools"] for turn in episode):
        raise ValueError("The resolved policy tool schema changed within a demonstration")
    path = episodes / f"{sha256(case_id.encode()).hexdigest()}.json"
    if path.exists():
        raise FileExistsError(f"Demonstration already recorded for {case_id}")
    _write_json(path, {"version": 1, "case_id": case_id, "turns": episode}, exclusive=True)
    return path


def _read_demonstrations(root):
    root = Path(root)
    files = sorted((root / "demonstrations").glob("*.json"))
    if not files:
        raise ValueError(f"No verified demonstrations in {root}")
    episodes = []
    case_ids = set()
    digest = sha256()
    for path in files:
        data = path.read_bytes()
        digest.update(data)
        value = json.loads(data)
        if value["version"] != 1 or value["case_id"] in case_ids or not value["turns"]:
            raise ValueError(f"Invalid SFT demonstration {path}")
        case_ids.add(value["case_id"])
        episodes.append(value["turns"])
    return episodes, digest.hexdigest(), TraceStore(root)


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


def _checkpoint(root, policy, optimizer, progress, run):
    import torch

    path = root / f"checkpoint-{progress['step']:06d}"
    with TemporaryDirectory(prefix=".save-", dir=root) as work:
        staging = Path(work) / "checkpoint"
        staging.mkdir()
        policy.model.save_pretrained(staging / "adapter", selected_adapters=["default"])
        torch.save({
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.random.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state(policy.config.device) if str(policy.config.device).startswith("cuda") else None
            ),
        }, staging / "trainer.pt")
        artifacts = {
            file.relative_to(staging).as_posix(): sha256(file.read_bytes()).hexdigest()
            for file in staging.rglob("*") if file.is_file()
        }
        (staging / "checkpoint.json").write_text(_json({
            "version": 1, "run": run, "progress": progress, "artifacts": artifacts,
        }) + "\n")
        staging.rename(path)
    return path


def _restore(path, policy, optimizer, run):
    import torch

    if path is None:
        return {"step": 0, "position": 0}
    path = Path(path)
    metadata = json.loads((path / "checkpoint.json").read_text())
    if metadata["version"] != 1 or _json(metadata["run"]) != _json(run):
        raise ValueError("Resume requires the original model, trainer settings, and training data")
    trainer_state = path / "trainer.pt"
    if sha256(trainer_state.read_bytes()).hexdigest() != metadata["artifacts"]["trainer.pt"]:
        raise ValueError("Trainer checkpoint checksum failed")
    state = torch.load(trainer_state, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.random.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], policy.config.device)
    return metadata["progress"].copy()


def _update(optimizer, loss):
    import torch

    if not bool(loss.isfinite()):
        raise ValueError("Training produced a nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not bool(gradient_norm > 0):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("Training produced no policy gradient")
    optimizer.step()
    return {"loss": float(loss.detach()), "gradient_norm": float(gradient_norm)}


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
            gpu_seconds=elapsed, gpu_type=torch.cuda.get_device_name(policy.config.device),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(policy.config.device),
        )
    return result


def train_sft(model_config, demonstrations_dir, output, *, steps=1, learning_rate=2e-5, seed=0, resume=None):
    """Fit only the assistant's response tokens. ``steps`` includes restored steps."""
    _steps(steps)
    started = time.monotonic()
    episodes, digest, store = _read_demonstrations(demonstrations_dir)
    locations = [(episode, turn) for episode, turns in enumerate(episodes) for turn in range(len(turns))]
    random.Random(seed).shuffle(locations)
    policy = load_policy(model_config, resume, trainable=True, seed=seed)
    optimizer = _optimizer(policy, learning_rate)
    run = {"stage": "sft", "config": policy.identity["config"], "data": digest, "seed": seed,
           "lr": learning_rate, "runtime": policy.identity.get("runtime")}
    progress = _restore(resume, policy, optimizer, run)
    if progress["step"] >= steps:
        raise ValueError("SFT target steps must exceed the restored step")
    output = _run_dir(output)
    _write_json(output / "run.json", run)
    while progress["step"] < steps:
        episode, index = locations[progress["position"] % len(locations)]
        history = []
        for earlier in episodes[episode][max(0, index - max(policy.config.receipt_history, policy.config.image_history - 1)):index]:
            history.append({**earlier, "observation": _unpack_observation(earlier["observation"], store)})
        turn = episodes[episode][index]
        observation = _unpack_observation(turn["observation"], store)
        _, inputs, _ = policy.prompt(observation, turn["tools"], history)
        tokenizer = policy.processor.tokenizer
        response = tokenizer.encode(turn["response"], add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            response.append(tokenizer.eos_token_id)
        if not response or len(response) > policy.config.max_response_tokens:
            raise ValueError("The demonstrated response exceeds the declared response budget or is empty")
        logprobs = policy.response_logprobs(inputs, response)
        metrics = _update(optimizer, -logprobs.mean())
        progress.update(step=progress["step"] + 1, position=progress["position"] + 1)
        checkpoint = _checkpoint(output, policy, optimizer, progress, run)
        _write_json(output / f"step-{progress['step']:06d}.json", metrics)
    result = {"status": "completed", "checkpoint": str(checkpoint), **progress, **_cost(policy, started)}
    _write_json(output / "summary.json", result)
    return result


def verify_sample(policy, sample, store, *, atol=0.05):
    """Verify saved visual preprocessing, sampled token sequence, and frozen-actor probabilities."""
    import torch

    if sample["policy"] != policy.identity:
        raise ValueError("Replay belongs to a different actor revision or runtime")
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("Replay tolerance must be finite and nonnegative")
    saved = store.read_inputs(sample["inputs"])
    images = [_rgb_image(store.read_image(image["path"])) for image in sample["images"]]
    rebuilt = policy.processor(text=[sample["prompt"]], images=images or None, return_tensors="pt")
    if set(rebuilt) != set(saved) or any(not torch.equal(value, saved[key]) for key, value in rebuilt.items()):
        raise ValueError("Replay image/token preprocessing differs from the sampled inputs")
    response = sample["response_tokens"]
    if sample["prompt_tokens"] != saved["input_ids"][0].tolist() or sample["response_mask"] != [True] * len(response):
        raise ValueError("Replay token identifiers or response mask differ from the sampled sequence")
    tokenizer = policy.processor.tokenizer
    if not response:
        raise ValueError("Replay has no sampled response tokens")
    stop = "eos" if response[-1] == tokenizer.eos_token_id else "max_response_tokens"
    if sample["stop"] != stop or (stop == "max_response_tokens" and len(response) != policy.config.max_response_tokens):
        raise ValueError("Replay stop boundary differs from the sampled response")
    with torch.no_grad():
        recomputed = policy.response_logprobs(saved, response)
    recorded = recomputed.new_tensor(sample["sampled_logprobs"])
    if recorded.shape != recomputed.shape or not bool(torch.isfinite(recorded).all() and torch.isfinite(recomputed).all()):
        raise ValueError("Replay sampled/recomputed log probabilities have invalid shapes or values")
    difference = float((recomputed - recorded).abs().max())
    if difference > atol:
        raise ValueError(f"Replay log probabilities differ by {difference:.5g} (tolerance {atol:g})")
    return difference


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


def _recovered_sample_pair(episode):
    failed_revision = None
    failed_index = None
    for index, turn in enumerate(episode["turns"]):
        if not isinstance(turn["call"], dict) or turn["call"].get("tool") != "grasp":
            continue
        receipt = turn["receipt"]
        if failed_revision is not None and failed_revision == turn["observation_id"] and receipt["controls"] > 0:
            first, second = (episode["samples"][entry] for entry in (failed_index, index))
            if any(image["observation_id"] == failed_revision for image in second["images"]):
                return first, second
        if receipt.get("reason") == "grasp_not_verified" and receipt["controls"] > 0:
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
        try:
            with torch.no_grad():
                ref = policy.response_logprobs(inputs, tokens)
        finally:
            policy.model.set_adapter("default")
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
    return value


def train_grpo(model_config, sft_checkpoint, cases, rollout, output, *, steps=1, group_size=4,
               max_groups=8, learning_rate=5e-6, seed=0, replay_tolerance=0.05, resume=None,
               rollout_identity=None, require_recovery_replay=False):
    """Call ``rollout(case, policy, seed)`` with a fresh reset for each group member."""
    import torch

    _steps(steps)
    started = time.monotonic()
    _steps(max_groups)
    if type(group_size) is not int or group_size < 2 or not cases:
        raise ValueError("GRPO requires training cases and a group size of at least two")
    if not math.isfinite(replay_tolerance) or replay_tolerance < 0:
        raise ValueError("Replay tolerance must be finite and nonnegative")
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
        "stage": "grpo", "config": policy.identity["config"], "reference": sha256(sft).hexdigest(),
        "cases": sha256(_json(cases).encode()).hexdigest(), "seed": seed, "lr": learning_rate,
        "group_size": group_size, "replay_tolerance": replay_tolerance,
        "rollout_identity": rollout_identity, "runtime": policy.identity.get("runtime"),
        "require_recovery_replay": require_recovery_replay,
    }
    progress = _restore(resume, policy, optimizer, setup)
    if progress["step"] >= steps:
        raise ValueError("GRPO target steps must exceed the restored step")
    output = _run_dir(output)
    _write_json(output / "run.json", setup)
    store = TraceStore(output / "trace")
    policy.store = store
    positions = random.Random(seed)
    case_order = list(cases)
    positions.shuffle(case_order)
    checkpoint = None
    mixed_groups = 0
    for _ in range(max_groups):
        position = progress["position"]
        case = case_order[position % len(case_order)]
        policy.identity["actor_step"] = progress["step"]
        episodes = []
        for member in range(group_size):
            episode_seed = int.from_bytes(sha256(f"{seed}:{position}:{member}".encode()).digest()[:8], "big")
            policy.reset(episode_seed)
            outcome = rollout(case, policy, episode_seed)
            episodes.append({
                "seed": episode_seed, "status": outcome["status"], "score": outcome.get("score"),
                "reason": outcome.get("reason"), "error": outcome.get("error"),
                "elapsed_s": outcome.get("elapsed_s"), "controls": outcome.get("controls"),
                "turns": _recorded_turns(outcome), "samples": list(policy.samples),
            })
        group_path = output / f"group-{position:06d}.json"
        evidence = {"case": case, "episodes": episodes}
        _write_json(group_path, evidence)
        if any(episode["status"] != "completed" for episode in episodes):
            raise RuntimeError(f"Incomplete GRPO group at {group_path}")
        rewards = [episode["score"]["success"] for episode in episodes]
        advantages = group_advantages(rewards)
        mixed_groups += int(advantages is not None)
        progress["position"] += 1
        if require_recovery_replay and not progress.get("recovery_verified"):
            pairs = (_recovered_sample_pair(episode) for episode in episodes if episode["score"].get("forced_miss"))
            pair = next((pair for pair in pairs if pair is not None), None)
            if pair is not None:
                replay_error = max(verify_sample(policy, sample, store, atol=replay_tolerance) for sample in pair)
                evidence["recovery_replay"] = {"max_replay_error": replay_error}
                progress["recovery_verified"] = True
            else:
                _write_json(group_path, {**evidence, "update": "waiting_for_recovery_replay"})
                continue
        if advantages is None:
            _write_json(group_path, {**evidence, "update": "zero_variance"})
            continue
        errors = [verify_sample(policy, sample, store, atol=replay_tolerance)
                  for episode in episodes for sample in episode["samples"]]
        optimizer.zero_grad(set_to_none=True)
        loss = sum(_grpo_episode(policy, optimizer, episode["samples"], advantage, store, group_size)
                   for episode, advantage in zip(episodes, advantages, strict=True))
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if not bool(gradient_norm > 0):
            raise ValueError("GRPO produced no policy gradient")
        optimizer.step()
        progress["step"] += 1
        checkpoint = _checkpoint(output, policy, optimizer, progress, setup)
        _write_json(group_path, {
            **evidence, "update": "completed", "loss": loss,
            "gradient_norm": float(gradient_norm), "max_replay_error": max(errors),
        })
        if progress["step"] == steps:
            break
    status = "completed" if progress["step"] == steps else "insufficient_mixed_reward_groups"
    if require_recovery_replay and not progress.get("recovery_verified"):
        status = "missing_recovery_replay"
    result = {
        "status": status,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "mixed_groups": mixed_groups, **progress, **_cost(policy, started),
    }
    _write_json(output / "summary.json", result)
    return result
