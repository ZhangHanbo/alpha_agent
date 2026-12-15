"""Public, defensive observation and robot-state projection."""

from copy import deepcopy

import numpy as np


def copy_observation(raw, revision, focus, *, trial_id=None):
    cameras = {}
    for name, source in raw["cameras"].items():
        if not isinstance(name, str):
            raise ValueError("Camera names must be strings")
        cameras[name] = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in source.items()
            if key
            in {
                "rgb",
                "depth",
                "intrinsics",
                "camera_to_world",
                "frame",
                "timestamp_s",
                "age_ms",
                "sequence",
                "missing",
                "stale",
            }
        }
    if focus is not None and focus in cameras:
        cameras = {focus: cameras[focus], **{name: camera for name, camera in cameras.items() if name != focus}}
    return {
        **{key: raw[key] for key in ("timestamp_s", "stale") if key in raw},
        "id": f"{trial_id}-obs-{revision}" if trial_id is not None else f"obs-{revision}",
        "instruction": str(raw["instruction"]),
        "proprio": np.asarray(raw["proprio"]).copy(),
        "cameras": cameras,
    }


def public_robot(raw):
    robot = {}
    for arm, state in raw.get("robot", {}).items():
        if not isinstance(arm, str) or not isinstance(state, dict):
            continue
        measurements = {}
        for key in (
            "ee_pose_wxyz",
            "gripper_width_m",
            "frame",
            "held_ref",
            "in_contact",
            "gripper_open",
            "bilateral_contact",
            "safe_state",
            "observed_lift_ref",
            "open_width_m",
        ):
            value = state.get(key)
            if isinstance(value, np.ndarray | np.generic):
                value = value.tolist()
            if isinstance(value, str | int | float | bool | list | tuple) and value is not None:
                measurements[key] = value
        robot[arm] = measurements
    return robot


class ObservationView:
    def __init__(self):
        self.trial_id: str | None = None
        self.reset()

    def reset(self):
        self.observation = None
        self.revision = 0
        self.focus = None
        self.robot = {}

    def capture(self, raw, revision, *, include_robot=False):
        self.observation = copy_observation(raw, revision, self.focus, trial_id=self.trial_id)
        if include_robot:
            self.robot = deepcopy(raw.get("robot", {}))
        self.revision = revision

    def select(self, camera):
        self.focus = camera
        self.observation = copy_observation(self.observation, self.revision, self.focus, trial_id=self.trial_id)

    def mark_stale(self):
        self.observation = {**self.observation, "stale": True}
