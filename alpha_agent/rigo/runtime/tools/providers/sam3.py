"""Pinned local SAM3 provider for prompt-based RGB segmentation."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
import subprocess

import numpy as np


SAM3_CODE = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
SAM3_WEIGHTS = "3c879f39826c281e95690f02c7821c4de09afae7"


class Sam3:
    def __init__(self, processor, max_detections, identity):
        self.identity = identity
        self.processor = processor
        self.max_detections = max_detections

    def segment(self, rgb, prompt=None, *, box=None):
        import torch
        from PIL import Image

        image = np.asarray(rgb)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("SAM3 needs an RGB uint8 frame")
        if box is not None and (box[2] <= 0 or box[3] <= 0):
            raise ValueError("invalid_visual_prompt")
        if not prompt and box is None:
            raise ValueError("missing_segmentation_prompt")
        with torch.inference_mode():
            state = self.processor.set_image(Image.fromarray(image))
            if prompt:
                state = self.processor.set_text_prompt(prompt, state)
            if box is not None:
                state = self.processor.add_geometric_prompt(box, True, state)
            scores = state["scores"].cpu().numpy().reshape(-1)
            boxes = state["boxes"].cpu().numpy().reshape(-1, 4)
            masks = state["masks"].cpu().numpy().reshape(-1, *image.shape[:2])
        indices = np.argsort(-scores, kind="stable")[:self.max_detections]
        return [
            {"score": float(scores[i]), "box": boxes[i].tolist(), "mask": masks[i].astype(bool)}
            for i in indices if np.isfinite(scores[i]) and np.isfinite(boxes[i]).all()
        ]

    __call__ = segment

    def close(self):
        self.processor = None


def build(config):
    root = Path(config["source_root"]).expanduser().resolve()
    checkpoint = Path(config["checkpoint"]).expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing SAM3 checkpoint: {checkpoint}")
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != SAM3_CODE:
        raise ValueError(f"SAM3 checkout must be pinned to {SAM3_CODE}")
    expected_hash = config.get("sha256")
    if not expected_hash:
        raise ValueError("Pin the SAM3 checkpoint bytes with sha256")
    with checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError("SAM3 checkpoint checksum does not match")
    threshold = float(config.get("threshold", 0.5))
    max_detections = int(config.get("max_detections", 8))
    if not 0 <= threshold <= 1 or max_detections < 1:
        raise ValueError("Invalid SAM3 detection settings")

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = config.get("device", "cuda")
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint), load_from_HF=False, device=device, eval_mode=True,
    )
    identity = {
        "source_revision": revision, "snapshot_revision": SAM3_WEIGHTS, "checkpoint_sha256": expected_hash,
        "threshold": threshold, "max_detections": max_detections,
    }
    return Sam3(Sam3Processor(model, device=device, confidence_threshold=threshold), max_detections, identity)
