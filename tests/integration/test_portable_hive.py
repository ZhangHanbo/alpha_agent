"""Exercise both V3 methods through real loopback HIVE and a simulated tick fixture."""

from contextlib import contextmanager
import json

import numpy as np
import pytest

from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.backends.libero import LiberoBackend
from alpha_agent.rigo.evaluation import native
from alpha_agent.rigo.evaluation.selection import SelectedTools
from alpha_agent.rigo.evaluation.v3.config import plan_experiment
from alpha_agent.rigo.interfaces.sdk import portable, trial_evaluation
from alpha_agent.rigo.runtime.tools.providers.hive_pi import HivePiActuator, LiberoActionLimits, LocalWebsocketPolicy
from alpha_agent_sdk import policies
from alpha_agent_sdk.host.registry import ComponentRegistry
from tests.fakes import FakeBackend, make_case

pytestmark = [pytest.mark.policy_wire, pytest.mark.cross_repo]

TOOL = "hive_pi05_libero"


class _Model:
    identity = {"model": "fixture", "tool_calls": True, "images": False}

    def preflight(self):
        return {"ready": True}

    def complete(self, messages, *, tools=None, tool_choice=None):
        names = {s["function"]["name"] for s in tools}
        assert TOOL in names and "vla_act" not in names
        args = {"subgoal": "hold", "max_controls": 5}
        return {
            "identity": self.identity,
            "text": "",
            "usage": {"cost_usd": 0},
            "tool_calls": [{"function": {"name": TOOL, "arguments": json.dumps(args)}}],
        }


class _Plant(FakeBackend):
    def __init__(self, server, ticks):
        super().__init__(
            capabilities={"vla_act"},
            tool_overrides={"vla_act": {"postconditions": ("policy_prefix",)}},
            success_after=7,
        )
        self.policy = LocalWebsocketPolicy(server.endpoint, expected_metadata=server.metadata)
        self.ticks = ticks
        self._vla_requests = set()

    def reset(self, case):
        observation = super().reset(case)
        self.case_identity["reset_sha256"] = "a" * 64
        return observation

    @property
    def _controls(self):
        return self.controls

    def _hive_observation(self):
        image = np.full((256, 256, 3), self.controls, np.uint8)
        return {"image": image, "wrist_image": image, "state": np.zeros(8), "control_step": self.controls}

    def _pose(self):
        return self.position, None

    def _hive_step(self, action, deadline):
        self.ticks.append(action.copy())
        assert self._run_controls(1) is None
        return False

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        assert name == "vla_act"
        limits = LiberoActionLimits((-2,) * 3, (2,) * 3, (0.05,) * 3, 20, 0.5)
        return LiberoBackend._execute_chunk(
            self, HivePiActuator(self.policy, limits), args, min(args["max_controls"], max_controls), envelope, lease
        )


@pytest.mark.parametrize("harness", ["policy_only", "agentic_libero"])
def test_v3_selected_hive_tool_and_real_raw_socket(monkeypatch, tmp_path, harness):
    registry = ComponentRegistry()
    registry.register_model("fixture", _Model)
    agent = {"harness": harness, "model": None if harness == "policy_only" else "fixture", "toolset": [TOOL]}
    config = {
        "contract": "alpha.eval/v1",
        "agent": agent,
        "environment": {"name": "libero_classic", "task": "fixture"},
        "evaluation": {"mode": "research", "profile": "direct", "trials": 1, "max_controls": 7, "max_calls": 3},
    }
    method, model, plugins = portable.components(registry, config, probe=True)
    plan = plan_experiment(
        portable.parse(config),
        factories={harness: method},
        resolve_cases=lambda *_: {"debug_cases": [], "test_cases": [make_case()]},
    )
    ticks = []
    with policies.diagnostic_server() as server:

        @contextmanager
        def worker(*args, **kwargs):
            yield _Plant(server, ticks)

        monkeypatch.setattr(episodes, "open_registered_worker", worker)
        monkeypatch.setattr(native, "open_backend", worker)
        env = {
            "backend": "alphagym",
            "simulator": {"env_id": "libero_classic", "env_task": "fixture"},
            "tools": {"profile": "motion", "sets": [], "include": ["vla_act"], "providers": {"vla": {}}},
            "runtime": {"max_controls_per_call": 5},
            "recording": "off",
            "evaluation_contract": "rigo.harness/v3",
        }
        base = native.native_tools(env)
        selected = SelectedTools(agent["toolset"], base, plugins)
        context = ({("libero_classic", "fixture"): (env, None, [])}, method, {})
        report = trial_evaluation._native(
            plan,
            context,
            tmp_path,
            registry,
            None,
            None,
            model_factory=model,
            selected=(base, selected),
        )
    assert report["status"] == "completed", report["tasks"]
    (trial,) = report["tasks"][0]["trials"]
    assert trial["status"] == "completed" and trial["task_success"], trial
    assert trial["model_calls"] == (0 if harness == "policy_only" else 2)
    assert trial["controls"] == len(ticks) == 7
    assert [(step["name"], step["step"] - step["start_step"]) for step in trial["tools"]] == [(TOOL, 5), (TOOL, 2)]
    np.testing.assert_array_equal(ticks, np.tile([0, 0, 0, 0, 0, 0, -1], (7, 1)))


def test_raw_client_drops_late_response_after_cancel(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from alpha_agent_sdk import PolicyError

    with policies.diagnostic_server() as server, ThreadPoolExecutor(max_workers=1) as worker:
        client = policies.connect(endpoint=server.endpoint, metadata=server.metadata)
        client.open("episode", "skill")
        started, finish = Event(), Event()
        original = client._wire.infer

        def pause(*args, **kwargs):
            result = original(*args, **kwargs)
            started.set()
            finish.wait(timeout=3)
            return result

        monkeypatch.setattr(client._wire, "infer", pause)
        image = np.zeros((256, 256, 3), np.uint8)
        obs = {"image": image, "wrist_image": image, "state": np.zeros(8), "prompt": "hold"}
        prediction = worker.submit(client.infer, obs, control_step=0)
        try:
            assert started.wait(timeout=2)
            client.cancel()
        finally:
            finish.set()
        with pytest.raises(PolicyError, match="cancelled"):
            prediction.result(timeout=2)
