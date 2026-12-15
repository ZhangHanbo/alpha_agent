"""Frozen RLDX-1 contact provider using the pinned RPent facade."""

from __future__ import annotations

from collections import deque
from hashlib import file_digest
from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import uuid

import numpy as np

from ....core.provenance import loaded_checkout, source_identity

RPENT_REVISION = "c5876ae37835013b5fc85c48321830ad54352f02"
RLDX_SOURCE_REVISION = "ebcfd13df5177e4b3e574bdf5a3b427c7c4a1e8a"
RLDX_CHECKPOINT_REVISION = "587e9ecdcc5e7184fcc17f58713908edff5af041"
RLDX_BACKBONE_REVISION = "4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7"
_STATE_KEYS = (
    "gripper_qpos", "base_position", "base_rotation", "end_effector_position_relative", "end_effector_rotation_relative",
)
_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
_ACTIONS = (("end_effector_position", 3), ("end_effector_rotation", 3), ("gripper_close", 1), ("base_motion", 4), ("control_mode", 1))


def _model_files(checkpoint):
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights:
        raise ValueError("No RLDX-1 RoboCasa365 weights were found in the checkpoint")
    files = {}
    for path in weights + sorted(checkpoint.glob("*.json")):
        with path.open("rb") as stream:
            files[path.name] = file_digest(stream, "sha256").hexdigest()
    return files


class RLDXProvider:
    def __init__(self, factory, *, controls_per_chunk, identity):
        self.factory = factory
        self.facade = None
        self.identity = identity
        self.controls_per_chunk = controls_per_chunk
        self.session = f"alpha_{uuid.uuid4().hex}"
        self.pending = deque()
        self.prompt = None
        self.fresh = True

    def _load(self):
        if self.facade is not None:
            return
        facade = self.factory()
        modality = facade.get_modality_config()
        offsets = tuple(modality["video_delta_indices"])
        max_history = int(modality["hist_maxlen"])
        if not offsets or any(type(offset) is not int or not -max_history < offset <= 0 for offset in offsets):
            raise ValueError("Invalid RLDX video history offsets")
        self.offsets = offsets
        self.history = deque(maxlen=max_history)
        self.facade = facade

    def reset(self):
        if self.facade is not None:
            self.facade.reset_session(session_id=self.session)
            self.history.clear()
        self.pending.clear()
        self.prompt = None
        self.fresh = True

    def begin(self, raw, prompt):
        self._load()
        if prompt != self.prompt:
            self.reset()
            self.prompt = prompt
            self.record(raw)
        # Reuse observations and memory across same-prompt retries, while discarding an
        # action chunk whose remaining commands were bounded by the previous call.
        self.pending.clear()

    def record(self, raw):
        if self.prompt is None:
            return
        state = {f"state.{key}": np.asarray(raw[f"state.{key}"], np.float32).copy() for key in _STATE_KEYS}
        videos = {f"video.{name}": np.asarray(raw[f"video.{name}"]).copy() for name in _CAMERAS}
        if any(frame.shape != (256, 256, 3) or frame.dtype != np.uint8 for frame in videos.values()):
            raise ValueError("RLDX-1 needs all three native 256×256 uint8 RGB views")
        self.history.append({**state, **videos})

    def next_action(self):
        if not self.pending:
            frames = list(self.history)
            selected = [frames[max(0, len(frames) - 1 + offset)] for offset in self.offsets]
            current = frames[-1]
            observation = {f"state.{key}": current[f"state.{key}"][None, None, :] for key in _STATE_KEYS}
            for name in _CAMERAS:
                key = f"video.{name}"
                observation[key] = np.stack([frame[key] for frame in selected])[None, ...]
            observation["annotation.human.task_description"] = [self.prompt]
            actions = self.facade.predict(observation, {"reset_memory": [self.fresh]}, session_id=self.session)
            parts = []
            for key, width in _ACTIONS:
                part = np.asarray(actions[f"action.{key}"])
                if part.ndim != 3 or part.shape[0] != 1 or part.shape[2] != width:
                    raise ValueError("RLDX-1 output does not match the PandaOmron action codec")
                parts.append(part[0])
            chunk = np.concatenate(parts, axis=-1)[:self.controls_per_chunk]
            if not len(chunk) or not np.isfinite(chunk).all():
                raise ValueError("RLDX-1 did not produce a finite native action chunk")
            self.pending.extend(chunk)
            self.fresh = False
        return self.pending.popleft()

    def close(self):
        self.reset()


def build(config):
    try:
        rpent = import_module("rpent")
        rldx = import_module("rldx")
        server = import_module("robots.robocasa.vla_server")
    except ImportError as error:
        raise RuntimeError("RLDX needs the pinned RPent runtime with its RoboCasa dependencies") from error
    rpent_identity = loaded_checkout(rpent, RPENT_REVISION, "rpent", config.get("rpent_root"))
    rldx_identity = loaded_checkout(rldx, RLDX_SOURCE_REVISION, "rldx", config.get("rldx_root"))
    expected_server = Path(rpent_identity["source_root"]) / "robots/robocasa/vla_server.py"
    if Path(server.__file__).resolve() != expected_server or server.RLDX_BACKBONE_REVISION != RLDX_BACKBONE_REVISION:
        raise ValueError("Loaded RPent RoboCasa VLA server does not match the pinned provider")
    source_identity(rpent_identity["source_root"], RPENT_REVISION, "robots/robocasa", "RPent RoboCasa")
    path = Path(config["checkpoint"]).expanduser().resolve()
    weight_identity = _model_files(path)
    expected_weights = config.get("checkpoint_files")
    if expected_weights is None and path.name != RLDX_CHECKPOINT_REVISION:
        raise ValueError("Use the pinned RLDX snapshot directory or supply checkpoint_files checksums")
    if expected_weights is not None and weight_identity != expected_weights:
        raise ValueError("RLDX checkpoint files do not match their recorded checksums")
    controls_per_chunk = config.get("controls_per_chunk", 8)
    if type(controls_per_chunk) is not int or not 1 <= controls_per_chunk <= 8:
        raise ValueError("RLDX controls_per_chunk must be an integer from 1 through 8")
    identity = {
        "name": "rpent-rldx1-robocasa365", "rpent": rpent_identity, "rldx": rldx_identity,
        "checkpoint_revision": RLDX_CHECKPOINT_REVISION, "backbone_revision": RLDX_BACKBONE_REVISION,
        "checkpoint_files": weight_identity, "controls_per_chunk": controls_per_chunk,
    }
    if find_spec("flash_attn") is None:
        os.environ.setdefault("RLDX_ATTN_IMPL", "sdpa")
    return RLDXProvider(lambda: server.RoboCasaVLAFacade(str(path)), controls_per_chunk=controls_per_chunk, identity=identity)
