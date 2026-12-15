"""Pinned frozen planner references for the shared tool interface."""

from .vlm.config import QWEN_4B, QWEN_4B_REVISION


FROZEN_MODELS = {
    "qwen-4b": {
        "source": QWEN_4B,
        "revision": QWEN_4B_REVISION,
    },
    "guava-4b": {
        "source": "AIcell/Guava-4B",
        "revision": "11bae581163ebcd77cd6f5ea6b1b03b7f3db952c",
    },
    "agenticroborl-sft": {
        "source": "ciciciciliu/AgenticRoboRL-Qwen3.5-9B",
        "revision": "d2afc0eece65fab27d2f08d062de9c71ef342fc3",
        "subfolder": "sft",
    },
    "mimo-9b": {
        "source": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        "revision": "1f09ddcc1a0ea45751ae0dfe2af20d533168c46f",
    },
}


def model_settings(policy):
    settings = dict(policy.get("model", {}))
    baseline = policy.get("baseline")
    if baseline is None:
        return settings
    if baseline not in FROZEN_MODELS:
        raise ValueError(f"Unknown frozen baseline {baseline!r}")
    preset = FROZEN_MODELS[baseline]
    if settings.keys() & {"source", "revision", "subfolder"}:
        raise ValueError("Use a frozen baseline or explicitly configure model source, revision and subfolder")
    return {**settings, **preset}
