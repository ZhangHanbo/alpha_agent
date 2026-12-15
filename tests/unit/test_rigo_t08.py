"""T08 dispatch and planner tests that do not require the native MPlib wheel."""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.backends import t08
from alpha_agent.rigo.backends.t08 import PICKS, SCHEDULE, TASK_ID, T08
from alpha_agent.rigo.runtime.drive import ActorDriver, run_driver
from alpha_agent.rigo.runtime.session import EpisodeSession


CASE = {"id": "t08-test", "task_id": TASK_ID, "seed": 0}


def test_t08_uses_freshly_settled_world_and_fingerprints_measured_joints(monkeypatch):
    @dataclass
    class Drawer:
        position_m: float = 0.0

    joints = np.zeros(7)
    world = SimpleNamespace(
        model=SimpleNamespace(model_sha256="a" * 64, urdf_path=Path("r1.urdf")),
        physics_step=120,
        task_object_body_ids={},
        robot_state=lambda arm: SimpleNamespace(qpos=joints, qvel=np.zeros(7)),
        drawer_state=Drawer,
        set_physics_hooks=lambda **kwargs: None,
        close=lambda: None,
        reset=lambda **kwargs: pytest.fail("A second scene reset changes the native contact solver state"),
    )
    native = SimpleNamespace(
        world=SimpleNamespace(TabletopRearrangementWorld=lambda **kwargs: world),
        motion_planning=SimpleNamespace(
            __file__=__file__,
            prepare_mplib_urdf=lambda source, target: target,
            SerialArmMotionPlanner=lambda **kwargs: None,
        ),
        executor=SimpleNamespace(T08PhysicalExecutor=lambda *args, **kwargs: None),
    )
    monkeypatch.setitem(sys.modules, "alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement", native)
    backend = T08.__new__(T08)
    backend.world = backend.scratch = backend._recorder = None
    backend.horizon, backend.identity, backend.config = 1000, {}, {}
    backend.observe = lambda: {}
    try:
        backend.reset(CASE)
        assert backend.controls == 0
        digest = backend.case_identity["reset_sha256"]
        assert digest == backend._reset_digest()
        joints[5] += 0.008
        assert digest != backend._reset_digest()
    finally:
        backend.close()


class FakeWorld:
    config = SimpleNamespace(gripper_max_width_m=0.08)
    task_object_body_ids = dict.fromkeys(PICKS, 1)

    def __init__(self):
        self.physics_step = 0
        self.drawer_open = False
        self.closed_complete = False
        self.held = {}
        self.placed = set()

    def goal_predicates(self):
        return {"plate": "plate_0" in self.placed, "bowl": "bowl_0" in self.placed,
                "mug": "mug_0" in self.placed, "drawer": self.closed_complete}

    def robot_state(self, arm):
        return SimpleNamespace(ee_pose_wxyz=[0.2, 0, 0.5, 1, 0, 0, 0],
                               gripper_width_m=0.06 if arm in self.held else 0.08)


class FakeExecutor:
    def __init__(self, world):
        self.world = world
        self.actions = []

    def _robot_bilateral_contact(self, arm, target):
        return self.world.held.get(arm) == target

    def execute_action(self, name, arguments):
        arm, target = arguments
        assert (name, arm, target) == SCHEDULE[len(self.actions)]
        self.actions.append((name, arm, target))
        self.world.physics_step += 1
        if name == "PICK":
            self.world.held[arm] = target
        elif name == "PLACE":
            assert self.world.held.pop(arm) == target
            self.world.placed.add(target)
        else:
            self.world.drawer_open = name == "OPEN"
            self.world.closed_complete = name == "CLOSE"


@pytest.fixture
def backend(monkeypatch):
    planner = ModuleType("alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.tamp")
    planner.solve_t08 = lambda **_: SimpleNamespace(
        planner="test-planner", actions=[SimpleNamespace(name=name, arguments=(arm, target))
                                         for name, arm, target in SCHEDULE])
    planner._pddlstream_checkout = lambda: Path("pddlstream")
    planner.schedule_t08 = tuple
    monkeypatch.setitem(sys.modules, planner.__name__, planner)
    revision = "a" * 40
    monkeypatch.setattr(t08.subprocess, "check_output", lambda *_args, **_kwargs: revision)
    backend = T08.__new__(T08)
    backend.world = FakeWorld()
    backend.executor = FakeExecutor(backend.world)
    backend.identity = {"task_solver_lock": {"commit": revision, "downward": {"commit": revision}}}
    backend.config, backend.embodiment = {}, {"name": "fake-t08"}
    backend.horizon = 30
    backend._initial_step, backend._guard, backend._held, backend._stop = 0, None, {}, False

    def observe():
        return {"instruction": "Arrange the objects", "proprio": [backend.controls], "cameras": {
            "view": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)},
        }, "robot": backend._robot(), "fixtures": {
            "drawer": {"state": "open" if backend.world.drawer_open else "closed"},
        }}

    backend.reset = lambda _: observe()
    backend.observe = observe
    return backend


@pytest.mark.parametrize("profile", ["manipulation", "t08-planner"])
def test_t08_calls_use_verified_dispatch_with_or_without_task_planner(backend, profile):
    session = EpisodeSession(backend, CASE, profile=profile, max_controls=30)
    before = session.observation["id"]
    denied = session.dispatch({"request_id": "wrong-arm", "observation_id": before,
                               "tool": "grasp", "args": {"arm": "left", "target": "plate_0"}})
    assert denied["status"] == "rejected" and denied["execution"]["controls"] == 0
    assert backend.executor.actions == []

    # Keep the invalid call's safety assertions independent of the oracle's progress.
    session = EpisodeSession(backend, CASE, profile=profile, max_controls=30)
    result = run_driver(session, ActorDriver(backend.oracle_act), seed=0)
    turns = result["history"]
    if profile == "t08-planner":
        planner, *turns = turns
        assert planner["call"]["tool"] == "plan_task"
        assert planner["receipt"]["execution"]["controls"] == 0
        assert planner["receipt"]["observation_id"] == before
        assert len(planner["receipt"]["execution"]["evidence"]["calls"]) == len(SCHEDULE)
    assert backend.executor.actions == list(SCHEDULE)
    assert all(turn["receipt"]["status"] == "ok" for turn in turns)
    assert all(turn["receipt"]["verification"]["verdict"] == "met" for turn in turns)
    assert result["score"]["success"]


def test_t08_motion_planner_returns_candidate_on_same_observation(backend, monkeypatch):
    def prepare(tool, arguments):
        assert tool == "ee_move"
        return {"feasible": True, "goal": arguments["position"], "joint_waypoints": [[0] * 7]}

    monkeypatch.setattr(backend, "plan_motion", prepare)
    session = EpisodeSession(backend, CASE, profile="t08-planner", max_controls=30)
    observation_id = session.observation["id"]
    receipt = session.dispatch({"tool": "plan_motion", "request_id": "plan", "observation_id": observation_id,
                                "args": {"arm": "right", "position": [0.3, 0, 0.7]}})
    assert receipt["status"] == "ok"
    assert receipt["execution"]["controls"] == 0
    assert receipt["execution"]["evidence"]["goal"] == [0.3, 0, 0.7]
    assert session.observation["id"] == observation_id
    assert backend.executor.actions == []
