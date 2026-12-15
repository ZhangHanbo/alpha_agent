"""Exercise v2 -> session -> LIBERO chunk -> HIVE without a simulator or a robot."""

from contextlib import contextmanager

import numpy as np

from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.backends.libero import LiberoBackend
from alpha_agent.rigo.evaluation import native, run_experiment
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.tools.providers.hive_pi import HivePiActuator, LiberoActionLimits
from alpha_agent_sdk import HarnessSpec
from tests.fakes import FakeBackend, make_case


class Plant(FakeBackend):
    def __init__(self, calls):
        super().__init__(capabilities={"vla_act"}, tool_overrides={"vla_act": {"postconditions": ("policy_prefix",)}})
        self.calls = calls
        self._vla_requests = set()

    def reset(self, case):
        result = super().reset(case)
        self.case_identity["reset_sha256"] = "a" * 64
        return result

    @property
    def _controls(self):
        return self.controls

    def _hive_observation(self):
        image = self.observe()["cameras"]["main"]["rgb"]
        return {"image": image, "wrist_image": image, "state": np.zeros(8), "control_step": self.controls}

    def _pose(self):
        return self.position, None

    def _hive_step(self, action, deadline):
        self._run_controls(1)
        return False

    def infer(self, observation, *, timeout_s):
        self.calls.append(observation)
        return {"actions": np.zeros((10, 7), np.float32)}

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        assert name == "vla_act"
        limits = LiberoActionLimits((-2,) * 3, (2,) * 3, (0.05,) * 3, 20, 0.5)
        actuator = HivePiActuator(self, limits)
        return LiberoBackend._execute_chunk(
            self, actuator, args, min(args["max_controls"], max_controls), envelope, lease
        )


class Workflow:
    def describe(self):
        return HarnessSpec("vla_trial_probe", "1", supports_debugging=True)

    def run_episode(self, episode, model, tools, **kwargs):
        def program(prompt):
            return {"skill_program": [{"tool": "vla_act", "args": {"subgoal": prompt, "max_controls": 1}}]}

        first = episode.observe()["observation"]["id"]
        episode.run_policy(program("hold"), request_id="initial")
        episode.run_policy(program("hold"), request_id="initial")
        episode.run_policy(program("hold"), mode="continue")
        episode.run_policy(program("stay"), mode="restart")
        assert episode.remaining_budget["controls"] == 5
        assert episode.remaining_budget["revisions"] == 0
        assert first != episode.observe()["observation"]["id"]
        episode.finish()
        return {}


def test_native_restart_isolates_policy_and_public_frame_ids(monkeypatch, tmp_path):
    calls = []

    @contextmanager
    def worker(*args, **kwargs):
        yield Plant(calls)

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    monkeypatch.setattr(native, "open_backend", worker)
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
        "tools": {"profile": "motion", "sets": [], "include": ["vla_act"], "providers": {"vla": {}}},
        "recording": "off",
    }
    tools = native.native_tools(config)
    report = run_experiment(
        {"cases": [make_case()], "revision_limits": [1], "max_controls": 8},
        backend_factory=lambda case: native.NativeBackend(config, tools, tmp_path),
        model_factory=lambda: None,
        harness_factory=Workflow,
        tools=tools,
    )
    (row,) = report["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["calls"] == row["controls"] == len(calls) == 3
    assert row["revisions"] == 1
    a, b = (t["id"] for t in row["trials"])
    assert a != b
    assert {r["episode_id"] for r in calls} == {row["episode_id"]}
    assert [r["trial_id"] for r in calls] == [a, a, b]
    assert [r["control_step"] for r in calls] == [0, 1, 0]
    assert [r["image"][0, 0, 0] for r in calls] == [0, 1, 0]
    assert len({r["observation_id"] for r in calls}) == 3
    assert calls[0]["skill_call_id"] == calls[2]["skill_call_id"]


def test_trial_scopes_temporary_references_even_at_the_same_control_step():
    def create(trial):
        return EpisodeSession(FakeBackend(), make_case(), trial_scope=("e", trial))

    def project(session):
        frame = session.observation["id"]
        reply = session.dispatch(
            {
                "request_id": "project",
                "observation_id": frame,
                "tool": "project_target",
                "args": {"camera": "main", "pixel": [1, 1]},
            }
        )
        return reply["execution"]["evidence"]["target"]

    before, after = create("a"), create("b")
    old_target, fresh = project(before), project(after)
    assert old_target != fresh
    for reason, frame in (
        ("stale_observation", before.observation["id"]),
        ("stale_or_unknown_target", after.observation["id"]),
    ):
        receipt = after.dispatch(
            {
                "request_id": reason,
                "observation_id": frame,
                "tool": "grasp",
                "args": {"arm": "arm", "target": old_target},
            }
        )
        assert receipt["status"] == "rejected" and receipt["reason"] == reason
        assert receipt["execution"]["controls"] == 0
    assert after.controls == 0
