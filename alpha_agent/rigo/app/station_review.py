"""Offline Harness port for a sealed station observation. Never imports a CAP client."""

from copy import deepcopy
from time import monotonic

from ..core.jsonio import read_json
from ..recording import validate_bundle
from ..recording.commands import safe_file
from ..runtime.tools.bindings import ToolBindings
from .harnesses import make_harness_run


class StationReviewPort:
    """Candidate review only. A reviewed snapshot has no execution lease or scheduler."""

    simulation = False

    def __init__(self, directory, instruction, *, vision, wall_s):
        from pathlib import Path

        directory = Path(directory)
        integrity = validate_bundle(directory)
        if not (integrity["valid"] and integrity["complete"]):
            raise ValueError("Station review requires a sealed bundle")
        manifest = read_json(directory / "manifest.json")
        if manifest["driver"] != "station" or manifest["mode"] != "observe":
            raise ValueError("Expected read-only station evidence")
        observation = read_json(safe_file(directory, "observation.json"))
        result = read_json(safe_file(directory, "result.json"))
        if not instruction.strip() or observation["id"] != result["observation_id"] or result["controls"] != 0:
            raise ValueError("Review needs an instruction and matching observation")
        cameras = observation["camera_metadata"]
        if vision:
            import numpy as np
            from PIL import Image

            for name, filename in observation["images"].items():
                with Image.open(safe_file(directory, filename)) as frame:
                    cameras[name]["rgb"] = np.asarray(frame.convert("RGB"))
        self.episode_id = result["episode_id"]
        self._snapshot = {
            "instruction": instruction,
            "id": observation["id"],
            "recorded": True,
            "timestamp_s": observation["timestamp_s"],
            "robot": observation["state"],
            "cameras": cameras,
        }
        self._deadline = monotonic() + wall_s
        self._finished = False

    @property
    def finished(self):
        return self._finished or monotonic() >= self._deadline

    def observe(self):
        return {
            "observation": deepcopy(self._snapshot),
            "tools": [],
            "mode": "observe",
            "budgets": {"controls": 0, "calls": 0, "wall_s": max(0.0, self._deadline - monotonic())},
            "episode_finished": self.finished,
        }

    def call(self, tool, args, *, observation_id):
        raise PermissionError("Station review has no tool execution capability")

    def finish(self):
        self._finished = True
        return {"episode_finished": True}


def review_station(directory, instruction, *, model, settings, wall_s=120):
    """Use an explicitly supplied model on public recorded data. No implicit external model selection."""
    if type(wall_s) not in (float, int) or not 0 < wall_s <= 900:
        raise ValueError("Bound station review to at most 900 seconds")
    method = make_harness_run(
        {"runtime": {"simulation": False}, "harness": {"kind": "agentic_libero", "settings": settings}}, model=model
    )
    port = StationReviewPort(directory, instruction, vision=method.settings["vision"], wall_s=wall_s)
    method.preflight()
    start = len(model.audit)
    outcome = method.binding.run_episode(port, model, ToolBindings({}), settings=method.settings)
    return {
        **outcome,
        "episode_id": port.episode_id,
        "model": model.identity,
        "model_completions": model.audit[start:],
        "review_only": True,
        "executed_requests": [],
    }
