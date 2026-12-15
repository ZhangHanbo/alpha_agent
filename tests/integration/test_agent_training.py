"""Regression coverage for observation replay and same-reset optimization."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.drivers.vlm.config import ModelConfig, QWEN35_LORA_TARGETS
from alpha_agent.rigo.drivers.vlm.model import VisionPolicy, eos_token_ids
from alpha_agent.rigo.drivers.vlm.parsing import format_sft_target, parse_response, prompt_opens_thinking
from alpha_agent.rigo.learn import grpo as grpo_module, sft as sft_module
from alpha_agent.rigo.learn.dataset import read_demonstrations, unpack_observation, write_demonstration
from alpha_agent.rigo.learn.grpo import group_advantages
from alpha_agent.rigo.learn.sample_replay import verify_sample
from alpha_agent.rigo.recording.sample_store import TraceStore


TOOLS = [{"name": "observe", "description": "Read the frame", "parameters": {"type": "object"}}]


def _observation():
    return {
        "id": "obs-1",
        "instruction": "Move the cube",
        "proprio": np.array([1.5]),
        "hidden_goal": "secret",
        "cameras": {
            "overhead": {"rgb": np.zeros((4, 4, 3), np.uint8), "frame": "world"},
            "hand": {"rgb": np.full((4, 4, 3), 7, np.uint8), "frame": "world"},
        },
    }


def test_demonstration_preserves_camera_order_and_excludes_private_observation(tmp_path):
    pytest.importorskip("PIL")
    call = {"id": "turn-0", "tool": "observe", "args": {}}
    path = write_demonstration(
        tmp_path,
        "reset-a",
        [
            {
                "observation": _observation(),
                "call": call,
                "tools": TOOLS,
                "receipt": {"status": "ok", "controls": 0, "hidden_goal": "secret"},
            }
        ],
    )
    assert "secret" not in path.read_text()
    episodes, _, store = read_demonstrations(tmp_path)
    turn = episodes[0][0]
    observation = unpack_observation(turn["observation"], store)
    assert list(observation["cameras"]) == ["overhead", "hand"]
    assert observation["cameras"]["hand"]["rgb"][2, 3, 0] == 7
    assert parse_response(turn["response"], 0) == call
    assert parse_response(f"```json\n{turn['response']}\n```", 0) == call
    mixed_text = f"Here is a call.\n```json\n{turn['response']}\n```"
    assert parse_response(mixed_text, 0) == mixed_text
    assert parse_response('{"finish":true}', 1) is None
    assert parse_response('{"finish":1}', 1) == '{"finish":1}'
    assert parse_response("malformed", 1) == "malformed"


def test_recovery_gate_requires_a_fresh_image_on_the_corrective_turn():
    call = {"id": "grasp", "tool": "grasp", "args": {}}
    failed = {
        "observation_id": "obs-0",
        "call": call,
        "receipt": {"status": "failed", "reason": "grasp_not_verified", "controls": 8, "observation_id": "obs-1"},
    }
    corrective = {
        "observation_id": "obs-1",
        "call": call,
        "receipt": {"status": "ok", "controls": 7, "observation_id": "obs-2"},
    }
    sample_a = {"images": [{"observation_id": "obs-0"}]}
    sample_b = {"images": [{"observation_id": "obs-1"}]}
    evidence = {"turns": [failed, corrective], "samples": [sample_a, sample_b]}
    assert grpo_module._recovered_sample_pair(evidence) == (sample_a, sample_b)
    sample_b["images"][0]["observation_id"] = "obs-0"
    assert grpo_module._recovered_sample_pair(evidence) is None


def test_group_advantages_use_native_outcomes_only():
    assert group_advantages([False, False]) is None
    assert group_advantages([True, False]) == [1.0, -1.0]
    with pytest.raises(ValueError, match="Boolean"):
        group_advantages([1, 0])


def _tiny_policy(root, checkpoint, seed):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    pytest.importorskip("PIL")
    from safetensors.torch import load_file, save_file

    class Tokenizer:
        bos_token_id = 0
        pad_token_id = 0
        eos_token_id = 9

        def decode(self, tokens, **_):
            return '{"tool":"observe","args":{}}'

        def encode(self, content, **_):
            return [1, 2, 3]

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **_):
            return json.dumps(messages, sort_keys=True)

        def __call__(self, *, text, images, return_tensors):
            ids = torch.tensor([[5, 4 + len(images or ()), len(text[0]) % 9]])
            pixels = torch.tensor([np.asarray(image).mean() for image in images or ()])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pixels}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.Parameter(torch.arange(10) / 30)
            self.register_buffer("reference", self.weights.detach().clone())
            self.adapter = "default"

        def forward(self, input_ids, pixel_values, logits_to_keep, **_):
            weights = self.weights if self.adapter == "default" else self.reference
            bias = torch.nn.functional.one_hot(input_ids % 10, 10) / 30
            logits = weights[None, None] + bias + pixel_values.mean() / 20
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

        def generate(self, input_ids, pixel_values, generation_config, **_):
            scores = []
            for _ in range(generation_config.max_new_tokens):
                logits = self.forward(input_ids, pixel_values, logits_to_keep=1).logits[:, 0]
                token = torch.multinomial(logits.softmax(-1), num_samples=1)
                input_ids = torch.cat((input_ids, token), -1)
                scores.append(logits)
                if token.item() == generation_config.eos_token_id:
                    break
            return SimpleNamespace(sequences=input_ids, scores=scores)

        def save_pretrained(self, path, **_):
            path.mkdir()
            save_file({"weights": self.weights.detach()}, path / "adapter_model.safetensors")

        def load_adapter(self, path, **_):
            self.reference.copy_(load_file(path / "adapter_model.safetensors")["weights"])

        def set_adapter(self, adapter):
            self.adapter = adapter

    model = Model()
    if checkpoint:
        state = load_file(Path(checkpoint) / "adapter/adapter_model.safetensors")
        model.load_state_dict(state, strict=False)
    config = ModelConfig(source=str(root), device="cpu", dtype="float32", max_response_tokens=4)
    return VisionPolicy(model, Processor(), config, seed=seed)


@pytest.mark.training
def test_recorded_multimodal_samples_are_replayed_and_verified(tmp_path):
    policy = _tiny_policy(tmp_path, None, 7)
    policy.store = TraceStore(tmp_path / "trace")
    call, sample = policy.act(_observation(), TOOLS, [])
    assert call == {"id": "turn-0", "tool": "observe", "args": {}}
    assert [image["camera"] for image in sample["images"]] == ["overhead", "hand"]
    assert verify_sample(policy, sample, policy.store, atol=1e-6) < 1e-6
    sample["images"].reverse()
    with pytest.raises(ValueError, match="preprocessing"):
        verify_sample(policy, sample, policy.store, atol=1e-6)


@pytest.mark.training
def test_checkpointed_sft_and_same_reset_grpo(tmp_path, monkeypatch):
    calls = []

    def load(_, checkpoint, *, trainable, seed):
        return _tiny_policy(tmp_path, checkpoint, seed)

    monkeypatch.setattr(sft_module, "load_policy", load)
    monkeypatch.setattr(grpo_module, "load_policy", load)
    demo = tmp_path / "demo"
    write_demonstration(
        demo,
        "train-a",
        [
            {
                "observation": _observation(),
                "tools": TOOLS,
                "call": {"id": "turn-0", "tool": "observe", "args": {}},
            }
        ],
    )
    sft = sft_module.train_sft(None, demo, tmp_path / "sft")
    resumed_sft = sft_module.train_sft(None, demo, tmp_path / "sft-resume", steps=2, resume=sft["checkpoint"])
    assert resumed_sft["position"] == 2

    def rollout(case, policy, seed):
        calls.append((case, seed))
        policy.act(_observation(), TOOLS, [])
        return {"status": "completed", "score": {"success": len(calls) % 2 == 0}}

    cases = [{"id": "train-a", "seed": 20}]
    grpo = grpo_module.train_grpo(None, resumed_sft["checkpoint"], cases, rollout, tmp_path / "grpo", max_groups=1)
    assert grpo["status"] == "completed"
    assert len({seed for _, seed in calls}) == 4
    assert all(case == cases[0] for case, _ in calls)
    second = grpo_module.train_grpo(
        None,
        resumed_sft["checkpoint"],
        cases,
        rollout,
        tmp_path / "grpo-resume",
        steps=2,
        max_groups=1,
        resume=grpo["checkpoint"],
    )
    assert second["step"] == 2
    assert len({seed for _, seed in calls}) == 8


@pytest.mark.training
def test_hosted_grpo_resume_after_checkpoint_commit(tmp_path, monkeypatch):
    from alpha_agent.rigo.learn.report import write_training_report

    def load(_, checkpoint, *, trainable, seed):
        return _tiny_policy(tmp_path, checkpoint, seed)

    monkeypatch.setattr(sft_module, "load_policy", load)
    monkeypatch.setattr(grpo_module, "load_policy", load)
    demo = tmp_path / "demo"
    write_demonstration(
        demo,
        "train-a",
        [
            {
                "observation": _observation(),
                "tools": TOOLS,
                "call": {"id": "turn-0", "tool": "observe", "args": {}},
            }
        ],
    )
    sft = sft_module.train_sft(None, demo, tmp_path / "sft")
    positions = []

    def sample_group(position, case, policy, seeds, store):
        positions.append(position)
        episodes = []
        for member, seed in enumerate(seeds):
            policy.reset(seed)
            policy.act(_observation(), TOOLS, [])
            episodes.append({"status": "completed", "score": {"success": member % 2 == 0}, "samples": policy.samples})
        return episodes

    cases = [{"id": "train-a", "seed": 20}]
    write = grpo_module._write_json

    def interrupt_after_commit(path, value, **options):
        if path.name == "group-000000.json" and value.get("update") == "completed":
            raise RuntimeError("interrupted after checkpoint commit")
        write(path, value, **options)

    first = tmp_path / "grpo"
    with monkeypatch.context() as patch:
        patch.setattr(grpo_module, "_write_json", interrupt_after_commit)
        with pytest.raises(RuntimeError, match="after checkpoint commit"):
            grpo_module.train_grpo(None, sft["checkpoint"], cases, None, first, batch_rollout=sample_group)
    assert json.loads((first / "group-000000.json").read_text())["update"] == "prepared"
    assert json.loads((first / "summary.json").read_text())["status"] == "failed"

    resumed = tmp_path / "grpo-resume"
    result = grpo_module.train_grpo(
        None,
        sft["checkpoint"],
        cases,
        None,
        resumed,
        steps=2,
        resume=first / "checkpoint-000001",
        batch_rollout=sample_group,
    )
    assert positions == [0, 1] and result["step"] == 2
    events = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [(row["event"], row["step"]) for row in events] == [
        ("started", None),
        ("group", 1),
        ("optimizer", 2),
        ("finished", 2),
    ]
    assert "Rigo GRPO training" in write_training_report(resumed, resumed / "report.html").read_text()


def test_thinking_parser_and_sft_target_formatting():
    call = {"id": "turn-0", "tool": "observe", "args": {}}
    raw_json = '{"tool":"observe","args":{}}'
    with_tags = f"<think>\nCheck the block position.\n</think>\n{raw_json}"
    prompt_opened = f"Check the block position.\n</think>\n```json\n{raw_json}\n```"
    unclosed = f"Check the block position.\n{raw_json}"

    assert parse_response(with_tags, 0) == with_tags
    assert parse_response(with_tags, 0, allow_thinking=True) == call
    assert parse_response(prompt_opened, 0, allow_thinking=True, prompt_opened_thinking=True) == call
    assert parse_response(unclosed, 0, allow_thinking=True, prompt_opened_thinking=True) == unclosed
    assert parse_response(f"Extra prose\n{raw_json}", 0, allow_thinking=True) == f"Extra prose\n{raw_json}"

    assert prompt_opens_thinking("<|im_start|>assistant\n<think>\n") is True
    assert prompt_opens_thinking("<|im_start|>assistant\n<think>\n\n</think>\n\n") is False
    assert (
        format_sft_target({"response": raw_json}, prompt_opened_thinking=True, enable_thinking=True)
        == f"\n</think>\n{raw_json}"
    )
    assert (
        format_sft_target(
            {"response": raw_json, "thinking": "plan grasp"},
            prompt_opened_thinking=True,
            enable_thinking=True,
        )
        == f"plan grasp\n</think>\n{raw_json}"
    )
    assert (
        format_sft_target(
            {"response": raw_json, "thinking": "plan grasp"},
            prompt_opened_thinking=False,
            enable_thinking=True,
        )
        == f"<think>\nplan grasp\n</think>\n{raw_json}"
    )
    assert format_sft_target({"response": raw_json}, prompt_opened_thinking=False, enable_thinking=False) == raw_json


def test_mimo_v26_config_and_multi_eos_resolution():
    from alpha_agent.rigo.drivers.baselines import model_settings
    from alpha_agent.rigo.app.legacy import build_legacy_manifest as _manifest, load_legacy_config as _config

    config_path = Path(__file__).resolve().parents[2] / "alpha_agent/agent/configs/alphagym_mimo_v26.json"
    config = _config(config_path)
    manifest = _manifest(config, "development", True)
    assert len(manifest["cases"]) == 4
    resolved = ModelConfig.parse(model_settings(config["policy"]))
    assert resolved.source == "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
    assert resolved.enable_thinking is True
    assert resolved.gradient_checkpointing is True
    assert resolved.lora_target_modules == QWEN35_LORA_TARGETS

    tok = SimpleNamespace(eos_token_id=2)
    mdl = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 0]))
    assert eos_token_ids(tok, mdl) == (2, 0)


@pytest.mark.training
def test_tiny_qwen35_mimo_v26_end_to_end_without_weight_downloads(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("safetensors")
    pytest.importorskip("PIL")

    import importlib.util

    smoke_path = Path(__file__).resolve().parents[2] / "deploy/qz/mimo_v26_smoke.py"
    spec = importlib.util.spec_from_file_location("mimo_v26_smoke", smoke_path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    snapshot = smoke.build_tiny_mimo_snapshot(tmp_path / "tiny-mimo")
    result = smoke._run_end_to_end(
        snapshot,
        device="cpu",
        dtype="float32",
        max_response_tokens=32,
        max_pixels=56 * 56,
        replay_tolerance=1e-4,
        work_dir=tmp_path / "run",
    )
    assert result["lora_coverage"]["linear_attn_tensors"] > 0
    assert result["lora_coverage"]["full_attn_tensors"] > 0
    assert result["lora_coverage"]["mlp_tensors"] > 0
    assert result["lora_coverage"]["visual_tensors"] == 0
    assert result["probe_replay_error"] < 1e-4
    assert result["sft_step2"]["step"] == 2
    assert result["sft_step2"]["position"] == 4
    assert result["grpo_step2"]["step"] == 2
