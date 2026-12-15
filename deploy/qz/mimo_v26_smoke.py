#!/usr/bin/env python3
"""Local (zero-download) and formal QZ smoke tests for MiMo-V2.6-Distill-Qwen-9B training.

Modes:
  tiny   (default) Build a tiny synthetic Qwen3_5ForConditionalGeneration + Qwen3VLProcessor
                   with a MiMo-V2.6-style <think>...</think> chat template and dual EOS tokens,
                   then run config validation, hybrid LoRA attachment, multimodal replay check,
                   SFT + resume, and GRPO + recovery replay gate + resume without downloading
                   or loading MiMo weights.
  formal           Run against a local staged MiMo-V2.6-Distill-Qwen-9B directory on QZ
                   (local_files_only=True, offline-safe) to verify GPU preflight, all-layer
                   Qwen3.5 LoRA coverage, real logprob replay tolerance, SFT + resume, and GRPO.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from alpha_agent.rigo.app.legacy_config import build_legacy_manifest, load_legacy_config
from alpha_agent.rigo.drivers.baselines import model_settings
from alpha_agent.rigo.drivers.vlm.checkpoint import load_policy
from alpha_agent.rigo.drivers.vlm.config import ModelConfig, QWEN35_LORA_TARGETS
from alpha_agent.rigo.drivers.vlm.parsing import parse_response, prompt_opens_thinking
from alpha_agent.rigo.learn.dataset import write_demonstration
from alpha_agent.rigo.learn.grpo import train_grpo
from alpha_agent.rigo.learn.sample_replay import verify_sample
from alpha_agent.rigo.learn.sft import train_sft
from alpha_agent.rigo.recording.sample_store import TraceStore


TOOLS = [
    {
        "name": "grasp",
        "description": "Approach, grasp, and lift an observed target.",
        "parameters": {
            "type": "object",
            "properties": {
                "arm": {"enum": ["left", "right"]},
                "target": {
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string"},
                        "pixel": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    },
                    "required": ["camera", "pixel"],
                },
            },
            "required": ["arm", "target"],
        },
    },
]

MIMO_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "<|im_start|>{{ message.role }}\n"
    "{%- if message.content is string %}{{ message.content }}"
    "{%- else %}{%- for item in message.content %}"
    "{%- if item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{%- elif item.type == 'text' %}{{ item.text }}{%- endif %}"
    "{%- endfor %}{%- endif %}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n"
    "{%- else %}<think>\n{%- endif %}{%- endif %}"
)


def build_tiny_mimo_snapshot(root: Path) -> Path:
    """Create a tiny random Qwen3.5 hybrid VLM checkpoint mirroring MiMo-V2.6 structure."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        GenerationConfig,
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|image_pad|>": 5,
        "<|video_pad|>": 6,
        "<think>": 7,
        "</think>": 8,
    }
    extra_tokens = [
        "system",
        "user",
        "assistant",
        "check",
        "grasp",
        "missed",
        "retry",
        "center",
        '{"tool":"grasp","args":{"arm":"right","target":{"camera":"base_0_rgb","pixel":[12,14]}}}',
        '{"finish":true}',
    ]
    for token in extra_tokens:
        vocab[token] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"],
        chat_template=MIMO_CHAT_TEMPLATE,
    )
    image_processor = Qwen2VLImageProcessor(
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 28 * 28, "longest_edge": 56 * 56},
    )
    video_processor = Qwen3VLVideoProcessor(patch_size=14, temporal_patch_size=2, merge_size=2)
    processor = Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=MIMO_CHAT_TEMPLATE,
    )
    processor.save_pretrained(root)

    torch.manual_seed(0)
    config = Qwen3_5Config(
        text_config={
            "vocab_size": len(vocab),
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "max_position_embeddings": 1024,
            "bos_token_id": 1,
            "eos_token_id": [2, 0],
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=3,
        vision_end_token_id=4,
    )
    model = Qwen3_5ForConditionalGeneration(config)
    model.generation_config = GenerationConfig(bos_token_id=1, eos_token_id=[2, 0], pad_token_id=0)
    model.save_pretrained(root)
    return root


def _sample_observation(obs_id: str, value: int):
    return {
        "id": obs_id,
        "instruction": "Move the red block across the table",
        "proprio": np.zeros(16, dtype=np.float32),
        "cameras": {
            "base_0_rgb": {"rgb": np.full((28, 28, 3), value, dtype=np.uint8), "frame": "world"},
            "wrist_rgb": {"rgb": np.full((28, 28, 3), (value + 17) % 255, dtype=np.uint8), "frame": "wrist"},
        },
    }


def _lora_coverage(model) -> dict:
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    linear_attn = [name for name in trainable if "linear_attn" in name]
    full_attn = [name for name in trainable if "self_attn" in name]
    mlp = [name for name in trainable if ".mlp." in name]
    visual = [name for name in trainable if ".visual." in name]
    return {
        "trainable_tensors": len(trainable),
        "linear_attn_tensors": len(linear_attn),
        "full_attn_tensors": len(full_attn),
        "mlp_tensors": len(mlp),
        "visual_tensors": len(visual),
    }


def _check_packaged_config() -> dict:
    config_path = Path(__file__).resolve().parents[2] / "alpha_agent/agent/configs/alphagym_mimo_v26.json"
    config = load_legacy_config(config_path)
    manifest = build_legacy_manifest(config, "development", smoke=True)
    resolved = ModelConfig.parse(model_settings(config["policy"]))
    assert resolved.source == "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
    assert resolved.enable_thinking is True
    assert resolved.gradient_checkpointing is True
    assert resolved.lora_target_modules == QWEN35_LORA_TARGETS
    return {
        "config": str(config_path),
        "protocol_sha256": manifest["protocol_sha256"],
        "smoke_cases": len(manifest["cases"]),
        "lora_target_modules": list(resolved.lora_target_modules),
    }


def _run_end_to_end(
    model_source: Path,
    *,
    device: str,
    dtype: str,
    max_response_tokens: int,
    max_pixels: int,
    replay_tolerance: float,
    work_dir: Path,
) -> dict:
    model_cfg = {
        "source": str(model_source),
        "device": device,
        "dtype": dtype,
        "max_response_tokens": max_response_tokens,
        "max_prompt_tokens": 4096,
        "max_pixels": max_pixels,
        "local_files_only": True,
        "enable_thinking": True,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "lora_target_modules": "qwen3_5",
        "gradient_checkpointing": True,
        "attn_implementation": "sdpa",
    }

    # 1. Verify load_policy + hybrid LoRA coverage + thinking prompt + replay check.
    policy = load_policy(model_cfg, trainable=True, seed=0, store=TraceStore(work_dir / "probe-trace"))
    coverage = _lora_coverage(policy.model)
    assert coverage["linear_attn_tensors"] > 0, f"Missing Gated DeltaNet LoRA targets: {coverage}"
    assert coverage["full_attn_tensors"] > 0, f"Missing full-attention LoRA targets: {coverage}"
    assert coverage["mlp_tensors"] > 0, f"Missing MLP LoRA targets: {coverage}"
    assert coverage["visual_tensors"] == 0, f"Vision tower should remain frozen: {coverage}"

    obs0 = _sample_observation("obs-0", 12)
    rendered, _, _ = policy.prompt(obs0, TOOLS, [])
    assert prompt_opens_thinking(rendered) or "enable_thinking" not in str(
        getattr(policy.processor, "chat_template", "")
    )
    _, probe_sample = policy.act(obs0, TOOLS, [])
    probe_replay_error = verify_sample(policy, probe_sample, policy.store, atol=replay_tolerance)

    # Verify thinking parser contract directly.
    parsed = parse_response(
        'check center\n</think>\n{"tool":"grasp","args":{"arm":"right","target":{"camera":"base_0_rgb","pixel":[12,14]}}}',
        0,
        allow_thinking=True,
        prompt_opened_thinking=True,
    )
    assert isinstance(parsed, dict) and parsed["tool"] == "grasp"

    del policy

    # 2. Write two verified demonstrations (one with thinking, one oracle-style without thinking).
    demos = work_dir / "demos"
    grasp_call = {
        "id": "turn-0",
        "tool": "grasp",
        "args": {"arm": "right", "target": {"camera": "base_0_rgb", "pixel": [12, 14]}},
    }
    write_demonstration(
        demos,
        "demo-nominal",
        [
            {
                "observation": obs0,
                "tools": TOOLS,
                "call": grasp_call,
                "thinking": "check center grasp",
                "receipt": {"status": "ok", "controls": 10, "observation_id": "obs-1"},
            },
            {
                "observation": _sample_observation("obs-1", 40),
                "tools": TOOLS,
                "call": None,
                "receipt": {"status": "stopped", "controls": 0, "observation_id": "obs-1"},
            },
        ],
    )

    # 3. SFT step 1 + resume to step 2 (with grad_accum=2 and gradient checkpointing active).
    sft1 = train_sft(
        model_cfg,
        demos,
        work_dir / "sft-1",
        steps=1,
        learning_rate=1e-4,
        seed=0,
        grad_accum=2,
        save_every=1,
    )
    sft2 = train_sft(
        model_cfg,
        demos,
        work_dir / "sft-2",
        steps=2,
        learning_rate=1e-4,
        seed=0,
        grad_accum=2,
        save_every=1,
        resume=sft1["checkpoint"],
    )
    assert sft2["step"] == 2 and sft2["position"] == 4

    # 4. GRPO step 1 + recovery replay gate + resume to step 2.
    episode_counter = {"n": 0}

    def rollout(case, live_policy, seed):
        episode_counter["n"] += 1
        obs_a = _sample_observation("obs-0", 12)
        obs_b = _sample_observation("obs-1", 88)
        live_policy.act(obs_a, TOOLS, [])
        failed_turn = {
            "observation": obs_a,
            "call": grasp_call,
            "receipt": {"status": "failed", "reason": "grasp_not_verified", "controls": 12, "observation_id": "obs-1"},
        }
        live_policy.act(obs_b, TOOLS, [failed_turn])
        corrective_turn = {
            "observation": obs_b,
            "call": grasp_call,
            "receipt": {"status": "ok", "controls": 10, "observation_id": "obs-2"},
        }
        return {
            "status": "completed",
            "score": {"success": episode_counter["n"] % 2 == 0, "forced_miss": True},
            "controls": 22,
            "history": [failed_turn, corrective_turn],
        }

    cases = [{"id": "relay-1005-left_to_right-forced_miss", "seed": 1005, "condition": "forced_miss"}]
    grpo1 = train_grpo(
        model_cfg,
        sft2["checkpoint"],
        cases,
        rollout,
        work_dir / "grpo-1",
        steps=1,
        group_size=2,
        max_groups=2,
        learning_rate=5e-5,
        seed=0,
        replay_tolerance=replay_tolerance,
        require_recovery_replay=True,
    )
    assert grpo1["status"] == "completed" and grpo1["recovery_verified"] is True

    grpo2 = train_grpo(
        model_cfg,
        sft2["checkpoint"],
        cases,
        rollout,
        work_dir / "grpo-2",
        steps=2,
        group_size=2,
        max_groups=2,
        learning_rate=5e-5,
        seed=0,
        replay_tolerance=replay_tolerance,
        require_recovery_replay=True,
        resume=grpo1["checkpoint"],
    )
    assert grpo2["status"] == "completed" and grpo2["step"] == 2

    return {
        "lora_coverage": coverage,
        "probe_replay_error": probe_replay_error,
        "sft_step2": {"step": sft2["step"], "position": sft2["position"], "elapsed_s": round(sft2["elapsed_s"], 3)},
        "grpo_step2": {
            "step": grpo2["step"],
            "mixed_groups": grpo2["mixed_groups"],
            "elapsed_s": round(grpo2["elapsed_s"], 3),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tiny", "formal"), default="tiny")
    parser.add_argument("--model-path", type=Path, help="Local staged MiMo-V2.6-Distill-Qwen-9B snapshot (formal mode)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--max-response-tokens", type=int, default=32)
    parser.add_argument("--max-pixels", type=int, default=56 * 56)
    parser.add_argument("--replay-tolerance", type=float, default=0.05)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)

    result = {"mode": args.mode, "packaged_config": _check_packaged_config()}
    if args.mode == "formal":
        if not args.model_path or not args.model_path.is_dir():
            raise ValueError("Formal mode requires --model-path pointing to a local staged MiMo-V2.6 snapshot")
        if args.device == "cpu":
            args.device = "cuda:0"
        if args.dtype == "float32":
            args.dtype = "bfloat16"
        if args.max_response_tokens == 32:
            args.max_response_tokens = 128
        if args.max_pixels == 56 * 56:
            args.max_pixels = 262144

    with tempfile.TemporaryDirectory(prefix="mimo-v26-smoke-") as tmp:
        work = args.work_dir.expanduser().resolve() if args.work_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        source = (
            build_tiny_mimo_snapshot(work / "tiny-mimo-v26")
            if args.mode == "tiny"
            else args.model_path.expanduser().resolve()
        )
        result["smoke"] = _run_end_to_end(
            source,
            device=args.device,
            dtype=args.dtype,
            max_response_tokens=args.max_response_tokens,
            max_pixels=args.max_pixels,
            replay_tolerance=args.replay_tolerance,
            work_dir=work / "run",
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
