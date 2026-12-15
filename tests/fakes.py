"""Deterministic simulator and policy stand-ins for Rigo contract tests."""

from collections import deque
from copy import deepcopy
import pickle

import numpy as np

from alpha_agent.rigo.core.errors import ControlAbort


HOME = [0.0, 0.0, 1.0]
DEFAULT_CAPABILITIES = frozenset({"ee_move", "gripper_set", "grasp", "place"})


def make_case(case_id="fixture", *, suite="alphagym", seed=7, **fields):
    return {"id": case_id, "suite": suite, "seed": seed, "task_id": "fixture", "split": "development", **fields}


class FakeBackend:
    """Script execution, feedback, and faults without a simulator dependency."""

    _optional = frozenset(
        {
            "plan_motion",
            "snapshot",
            "restore",
            "set_tick_guard",
            "set_recorder",
            "request_stop",
            "evaluator_truth",
            "evaluator_label",
            "inject_grasp_miss",
            "oracle_act",
            "native_oracle",
        }
    )

    def __init__(
        self,
        *,
        capabilities=DEFAULT_CAPABILITIES,
        disabled_hooks=(),
        observations=None,
        scores=None,
        outcomes=(),
        success_after=None,
        held=None,
        actor=None,
        tool_overrides=None,
    ):
        self.capabilities = frozenset(capabilities)
        self.disabled_hooks = frozenset(disabled_hooks)
        if self.disabled_hooks - self._optional:
            raise ValueError("Unknown optional backend hook")
        self.identity = {"backend": "deterministic-fixture", "revision": 1}
        self.embodiment = {
            "name": "fixture-arm",
            "arms": ["arm"],
            "frames": ["world"],
            "cameras": ["main"],
            "control_hz": 20,
            "gripper_width_m": [0.0, 0.08],
            "safe_poses": {"arm": {"frame": "world", "position": HOME}},
        }
        self.tool_overrides = tool_overrides or {}
        self._observations = observations or {}
        self._scores = scores or {}
        self._outcomes = tuple(outcomes)
        self._success_after = success_after
        self._initial_held = held
        self._actor = actor
        self._guard = self._recorder = None
        self.on_tick = None
        self.closed = False
        self.reset_count = 0

    def __getattribute__(self, name):
        if name in object.__getattribute__(self, "_optional") and name in self.disabled_hooks:
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    @property
    def clock(self):
        return {"sim_step": self.controls, "sim_time_s": self.controls / self.embodiment["control_hz"]}

    def reset(self, case):
        self.reset_count += 1
        self.last_case = deepcopy(case)
        self.case_identity = {"seed": case.get("seed", 0), "task": case.get("task_id", "fixture")}
        self.position = list(HOME)
        self.held = self._initial_held
        self.width = 0.04 if self.held else 0.08
        self.controls = 0
        self.commands, self.previews, self.stops = [], [], []
        self.native_control_limits = []
        self.pending = deque(self._outcomes)
        self._stop_requested = False
        self._miss_pending = case.get("condition") == "forced_miss"
        self._miss_injected = False
        if self._actor is not None:
            self._actor.reset(case["seed"])
        self._record()
        return self.observe()

    def observe(self):
        camera = {
            "rgb": np.full((3, 4, 3), self.controls % 256, dtype=np.uint8),
            "depth": np.ones((3, 4), dtype=np.float32),
            "intrinsics": np.eye(3),
            "camera_to_world": np.eye(4),
            "frame": "world",
        }
        robot = {
            "ee_pose_wxyz": [*self.position, 1, 0, 0, 0],
            "frame": "world",
            "gripper_width_m": self.width,
            "gripper_open": self.width >= 0.07,
            "held_ref": self.held,
            "bilateral_contact": bool(self.held),
        }
        return {
            "instruction": "Move the fixture arm.",
            "proprio": [self.controls, self.width],
            "robot": {"arm": robot},
            "cameras": {"main": camera},
            **deepcopy(self._observations.get(self.controls, {})),
        }

    def score(self):
        success = self._success_after is not None and self.controls >= self._success_after
        return {
            "success": success,
            "terminated": success,
            "truncated": False,
            "control_steps": self.controls,
            "forced_miss": self._miss_injected,
            **deepcopy(self._scores.get(self.controls, {})),
        }

    def plan_motion(self, name, args):
        self.previews.append((name, deepcopy(args)))
        if name != "ee_move":
            return None
        return {"feasible": True, "goal": args["position"], "frame": "world"}

    def execute(self, name, args, *, max_controls):
        return self.execute_bounded(name, args, max_controls=max_controls, envelope={}, lease={})

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        self.commands.append((name, deepcopy(args)))
        self.native_control_limits.append(max_controls)
        if name in {"plan_task", "plan_motion"}:
            return {"status": "ok", "controls": 0, "evidence": {"candidates": []}}
        outcome = self.pending.popleft() if self.pending else {}
        if isinstance(outcome, Exception):
            raise outcome
        steps = min(outcome.get("controls", 1), max_controls)
        start = self.controls
        stop = self._run_controls(steps)
        if stop:
            return {"status": "failed", "controls": self.controls - start, "reason": stop}
        if "reason" in outcome:
            return {"status": "failed", **outcome, "controls": self.controls - start}
        if name == "ee_move":
            self.position = list(args["position"])
        elif name == "gripper_set":
            self.width = args["width_m"]
            if self.width >= 0.07:
                self.held = None
        elif name == "grasp":
            if self._miss_pending:
                self._miss_pending, self._miss_injected = False, True
                return {"status": "failed", "controls": self.controls - start, "reason": "grasp_not_verified"}
            self.held, self.width = "fixture", 0.04
        elif name == "place":
            self.held, self.width = None, 0.08
        return {"status": "ok", **outcome, "controls": self.controls - start}

    def _run_controls(self, steps):
        for _ in range(steps):
            if self._stop_requested:
                return "operator_stop"
            if self._guard is not None:
                try:
                    self._guard()
                except ControlAbort as error:
                    return str(error)
            self.controls += 1
            self._record()
            if self.on_tick is not None:
                self.on_tick(self.controls)
        return "operator_stop" if self._stop_requested else None

    def stop(self, mode):
        self.stops.append(mode)
        return {"state": "halted"}

    def set_tick_guard(self, guard):
        self._guard = guard

    def set_recorder(self, recorder):
        self._recorder = recorder

    def _record(self):
        if self._recorder is not None:
            observation = self.observe()
            self._recorder(
                self.controls, self.clock["sim_time_s"], observation["robot"], {}, lambda: observation["cameras"]
            )

    def request_stop(self):
        self._stop_requested = True
        return True

    def evaluator_truth(self):
        return {"objects": {"fixture": {"pose_wxyz": [0.2, 0.0, 0.1, 1, 0, 0, 0]}}}

    def evaluator_label(self, call, expectations, faults):
        return None

    def inject_grasp_miss(self):
        self._miss_pending = True
        return True

    def oracle_act(self, observation, tools, history):
        return self._actor.act(observation, tools, history) if self._actor is not None else None

    def native_oracle(self, case):
        return self.score()

    def snapshot(self):
        return pickle.dumps((self.controls, self.position, self.width, self.held))

    def restore(self, blob):
        self.controls, self.position, self.width, self.held = pickle.loads(blob)

    def close(self):
        self.closed = True


class FakeSegmenter:
    def __call__(self, image, prompt=None, **options):
        height, width = image.shape[:2]
        return [{"mask": np.ones((height, width), dtype=bool), "box": [0, 0, width, height], "score": 0.75}]

    def close(self):
        pass


class ScriptedActor:
    def __init__(self, actions):
        self.actions = tuple(actions)

    def reset(self, seed, task_card=None):
        self.pending = iter(self.actions)

    def act(self, context, tools=None, history=None):
        return deepcopy(next(self.pending, None))
