"""Freeze the rendered Rigo prompt and retained camera order."""

import json

import numpy as np

from alpha_agent.rigo.drivers.vlm.config import ModelConfig
from alpha_agent.rigo.drivers.vlm.model import VisionPolicy

from tests.fakes import FakeBackend, make_case


class FakeProcessor:
    chat_template = {"default": "enable_thinking"}

    def apply_chat_template(self, messages, **options):
        self.options = options
        return json.dumps(messages, ensure_ascii=False)

    def __call__(self, *, text, images, return_tensors):
        assert return_tensors == "pt" and text and images
        return {"input_ids": np.zeros((1, 4), dtype=np.int32)}


def test_prompt_golden(golden):
    backend = FakeBackend()
    observation = backend.reset(make_case())
    observation.update(id="obs-1", rigo_context={"contract": "rigo/v1", "mode": "bounded_auto"})
    observation["cameras"]["wrist"] = observation["cameras"]["main"]
    observation["focus_camera"] = "wrist"
    previous = backend.observe()
    previous["id"] = "obs-0"
    history = [
        {
            "observation": previous,
            "call": {"tool": "focus_view", "args": {"camera": "wrist"}},
            "receipt": {"status": "ok", "observation_id": "obs-0"},
        }
    ]

    policy = VisionPolicy.__new__(VisionPolicy)
    policy.config = ModelConfig(device="cpu", enable_thinking=True)
    policy.processor = FakeProcessor()
    rendered, _, frames = policy.prompt(observation, [{"name": "focus_view", "parameters": {}}], history)
    golden(
        "prompt",
        {
            "rendered": rendered,
            "template_options": policy.processor.options,
            "images": [metadata for metadata, _ in frames],
        },
    )
