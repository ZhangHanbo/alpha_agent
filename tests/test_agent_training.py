"""Regression coverage for observation replay and same-reset optimization."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.agent.model import ModelConfig, TraceStore, VisionPolicy, parse_response
from alpha_agent.agent import training


TOOLS = [{"name": "observe", "description": "Read the frame", "parameters": {"type": "object"}}]


def _observation():
    return {
        "id": "obs-1", "instruction": "Move the cube", "proprio": np.array([1.5]),
        "hidden_goal": "secret",
        "cameras": {
            "overhead": {"rgb": np.zeros((4, 4, 3), np.uint8), "frame": "world"},
            "hand": {"rgb": np.full((4, 4, 3), 7, np.uint8), "frame": "world"},
        },
    }


def test_demonstration_preserves_camera_order_and_excludes_private_observation(tmp_path):
    pytest.importorskip("PIL")
    call = {"id": "turn-0", "tool": "observe", "args": {}}
    path = training.write_demonstration(tmp_path, "reset-a", [{
        "observation": _observation(), "call": call, "tools": TOOLS,
        "receipt": {"status": "ok", "controls": 0, "hidden_goal": "secret"},
    }])
    assert "secret" not in path.read_text()
    episodes, _, store = training._read_demonstrations(tmp_path)
    turn = episodes[0][0]
    observation = training._unpack_observation(turn["observation"], store)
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
        "observation_id": "obs-0", "call": call,
        "receipt": {"status": "failed", "reason": "grasp_not_verified", "controls": 8, "observation_id": "obs-1"},
    }
    corrective = {
        "observation_id": "obs-1", "call": call,
        "receipt": {"status": "ok", "controls": 7, "observation_id": "obs-2"},
    }
    sample_a = {"images": [{"observation_id": "obs-0"}]}
    sample_b = {"images": [{"observation_id": "obs-1"}]}
    evidence = {"turns": [failed, corrective], "samples": [sample_a, sample_b]}
    assert training._recovered_sample_pair(evidence) == (sample_a, sample_b)
    sample_b["images"][0]["observation_id"] = "obs-0"
    assert training._recovered_sample_pair(evidence) is None


def test_group_advantages_use_native_outcomes_only():
    assert training.group_advantages([False, False]) is None
    assert training.group_advantages([True, False]) == [1.0, -1.0]
    with pytest.raises(ValueError, match="Boolean"):
        training.group_advantages([1, 0])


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


def test_recorded_multimodal_samples_are_replayed_and_verified(tmp_path):
    policy = _tiny_policy(tmp_path, None, 7)
    policy.store = TraceStore(tmp_path / "trace")
    call, sample = policy.act(_observation(), TOOLS, [])
    assert call == {"id": "turn-0", "tool": "observe", "args": {}}
    assert [image["camera"] for image in sample["images"]] == ["overhead", "hand"]
    assert training.verify_sample(policy, sample, policy.store, atol=1e-6) < 1e-6
    sample["images"].reverse()
    with pytest.raises(ValueError, match="preprocessing"):
        training.verify_sample(policy, sample, policy.store, atol=1e-6)


def test_checkpointed_sft_and_same_reset_grpo(tmp_path, monkeypatch):
    calls = []

    def load(_, checkpoint, *, trainable, seed):
        return _tiny_policy(tmp_path, checkpoint, seed)

    monkeypatch.setattr(training, "load_policy", load)
    demo = tmp_path / "demo"
    training.write_demonstration(demo, "train-a", [{
        "observation": _observation(), "tools": TOOLS,
        "call": {"id": "turn-0", "tool": "observe", "args": {}},
    }])
    sft = training.train_sft(None, demo, tmp_path / "sft")
    resumed_sft = training.train_sft(None, demo, tmp_path / "sft-resume", steps=2, resume=sft["checkpoint"])
    assert resumed_sft["position"] == 2

    def rollout(case, policy, seed):
        calls.append((case, seed))
        policy.act(_observation(), TOOLS, [])
        return {"status": "completed", "score": {"success": len(calls) % 2 == 0}}

    cases = [{"id": "train-a", "seed": 20}]
    grpo = training.train_grpo(None, resumed_sft["checkpoint"], cases, rollout, tmp_path / "grpo", max_groups=1)
    assert grpo["status"] == "completed"
    assert len({seed for _, seed in calls}) == 4
    assert all(case == cases[0] for case, _ in calls)
    second = training.train_grpo(
        None, resumed_sft["checkpoint"], cases, rollout, tmp_path / "grpo-resume", steps=2,
        max_groups=1, resume=grpo["checkpoint"],
    )
    assert second["step"] == 2
    assert len({seed for _, seed in calls}) == 8
