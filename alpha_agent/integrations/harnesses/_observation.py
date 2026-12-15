"""Project public episode receipts and bounded RGB model inputs."""

import base64
from collections.abc import Mapping
import io
import json

import numpy as np


def _json_default(value):
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    raise TypeError(f"Unsupported public episode value {type(value).__name__}")


def dump(value):
    return json.dumps(value, allow_nan=False, default=_json_default)


def _cameras(value):
    observation = value.get("observation")
    cameras = observation.get("cameras") if isinstance(observation, Mapping) else None
    return cameras if isinstance(cameras, Mapping) else {}


def public_payload(value):
    """Retain camera metadata and grounded references without embedding image arrays."""
    cameras = {}
    for name, camera in _cameras(value).items():
        view = {key: item for key, item in camera.items() if key not in {"rgb", "depth"}}
        if isinstance(rgb := camera.get("rgb"), np.ndarray) and rgb.ndim >= 2:
            view.update(height=rgb.shape[0], width=rgb.shape[1])
        view["depth_available"] = "depth" in camera
        cameras[name] = view
    if not cameras:
        return value
    return {**value, "observation": {**value["observation"], "cameras": cameras}}


def camera_blocks(value):
    """Encode up to three public camera views without writing them to disk."""
    cameras = [(name, view["rgb"]) for name, view in _cameras(value).items() if isinstance(view.get("rgb"), np.ndarray)]
    if not cameras:
        return []
    from PIL import Image

    content = []
    for name, rgb in cameras[:3]:
        image = Image.fromarray(rgb).convert("RGB")
        image.thumbnail((640, 640))
        with io.BytesIO() as stream:
            image.save(stream, format="JPEG", quality=85)
            encoded = base64.b64encode(stream.getvalue()).decode("ascii")
        content.extend(
            [
                {"type": "text", "text": f"Camera {name}"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            ]
        )
    return content
