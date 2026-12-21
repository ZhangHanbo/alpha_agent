"""Exercise the native trial, recorder and scheduler with a deterministic fake sensor endpoint."""

from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent_sdk import HarnessSpecV3, Rigo
from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.backends import autolife
from alpha_agent.rigo.backends.alphagym_env import AlphaGymEnvBackend
from alpha_agent.rigo.eval import catalog
from alpha_agent.rigo.evaluation import native
from alpha_agent.rigo.evaluation.protocol import code
from alpha_agent.rigo.evaluation.v3.trial import ContinuousTrial
from alpha_agent.rigo.runtime.tools import definitions
from alpha_agent.rigo.runtime.worker.host import WorkerHost


class SensorEnv:
    default_camera = "topdown_rgb"
    action_spec = SimpleNamespace(
        contract="metered", shape=(72,), low=-np.ones(72), high=np.ones(72), prepare=np.asarray
    )

    def __init__(self, instance, records):
        self.instance = instance
        self.actions = []
        self.ticks = 0
        records.append(self)

    def reset(self, *, seed):
        info = {
            "reset_sha256": self.instance * 64,
            "instance_id": self.instance,
            "control_dt": 0.1,
            "sim_time": 0.0,
            "physics_dt": 0.02,
            "horizon": 15,
            "autolife_model": {},
            "asset_root_pose": {},
            "action_limits": {},
            "static_collision": {},
            "hidden_goal": "judge-only",
        }
        return self.observe(np.zeros(72)), info

    def observe(self, command):
        return {
            "proprioception": {
                "executed_action": command,
                "qpos": np.zeros(36),
                "qvel": np.zeros(36),
                "base_pose_wxyz": np.zeros(7),
                "lidar": {"scans": {"front": {"ranges_m": [None, 1.0]}}},
            },
            "cameras": {},
        }

    def step(self, action):
        self.actions.append(action.copy())
        self.ticks += 1
        return self.observe(action), 0, False, False, {"sim_time": self.ticks / 10}

    def render(self, name):
        return {"rgb": np.full((16, 16, 3), self.ticks, np.uint8)}

    def evaluate_terminal(self, *, require_evaluation_ready, on_step=None, snapshot_only=False):
        assert not require_evaluation_ready
        if snapshot_only:
            assert on_step is None and self.ticks == 3
            return {
                "objects": {"fixture": {"at_goal": True, "position_error_m": 0.1, "linear_speed_m_s": 0.2}},
                "task_success": True,  # A static observation must never turn a protective stop into success.
            }
        assert not np.any(self.actions[-1][36:])
        for _ in range(10):
            self.ticks += 1
            on_step()
        return {
            "task_success": self.instance == "b",
            "objects": {"fixture": {"at_goal": self.instance == "b"}},
            "terminal_check": {"simulation_steps": 10},
        }

    def close(self):
        pass


class Executor:
    fault = None

    def __init__(self, port):
        assert "hidden_goal" not in port.info
        self.port = port

    def call(self, name, args):
        if name == "fixture_look":
            with pytest.raises(ValueError, match="Camera"):
                self.port.render("topdown_rgb")
            self.port.render("head_camera")
            return {"images": [{"type": "image", "mimeType": "image/png", "data": "dGVzdA=="}]}
        if name == "fixture_stop":
            self.fault = {"reason": "test stop"}
            return {}
        assert self.port.remaining == 4
        for _ in range(3):
            self.port.step(np.full(72, 0.2))
        return {"remaining": self.port.remaining}


NAMES = ["fixture_move", "fixture_look", "fixture_stop"]


class Live:
    def describe(self):
        return HarnessSpecV3("sensor-test", "1", requires_artifact=True, supports_debugging=True, requires_model=False)

    @staticmethod
    def drive(trial, stop=False):
        view = trial.observe()
        assert not view["observation"]["cameras"]
        key = view["observation"]["id"]
        look = trial.call("fixture_look", {}, observation_id=key)["receipt"]
        assert look["execution"]["controls"] == 0
        assert look["execution"]["evidence"]["images"][0]["data"] == "dGVzdA=="
        move = trial.call("fixture_move", {}, observation_id=key)
        assert move["receipt"]["execution"]["controls"] == 3
        assert move["receipt"]["execution"]["evidence"]["remaining"] == 1
        if stop:
            result = trial.call("fixture_stop", {}, observation_id=move["observation"]["id"])
            assert result["trial_finished"]
        trial.finish()
        return {}

    def debug_task(self, task, model, tools, *, experience, settings):
        assert [spec["name"] for spec in tools.specs] == NAMES
        for index in range(5):
            row = task.run_debug_trial(
                lambda trial, stop=index == 1: self.drive(trial, stop=stop),
                initialization="repeat" if index else "next",
            )
            assert row["status"] == "completed", row
            assert "native_metrics" not in json.dumps(row) and "position_error_m" not in json.dumps(row)
        return {"session_snapshot": {"history": [1, 2, 3, 4, 5]}}

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        assert artifact["session_snapshot"]["history"] == [1, 2, 3, 4, 5]
        artifact["session_snapshot"]["history"].append(6)
        return self.drive(trial)


def test_live_trial_history_terminal_and_recordings(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    endpoints = {"a": "alpha:1", "b": "beta:2"}
    records = []
    specs = [
        dict(
            name=name,
            effect="read" if name == "fixture_look" else "action",
            parameters={"type": "object"},
            description=name,
        )
        for name in reversed(NAMES)
    ]
    plugin = SimpleNamespace(tool_specs=lambda: specs, AutoLifeExecutor=Executor)
    monkeypatch.setitem(sys.modules, "cap_harness.autolife", plugin)
    tools = tuple(definitions._autolife_tools())
    for mod in (definitions, autolife):
        monkeypatch.setattr(mod, "AUTOLIFE_TOOLS", tools)
    for tool in tools:
        monkeypatch.setitem(definitions.REGISTRY, tool.name, tool)

    def factory(name, *, task, instance_id, endpoint, cameras):
        assert name == "autolife" and task == "mobile_push"
        assert endpoint == endpoints[instance_id] and cameras == ()
        return SensorEnv(instance_id, records)

    @contextmanager
    def worker(module, config, *, recording=None, **kwargs):
        backend = AlphaGymEnvBackend(
            factory,
            config["env_id"],
            config["env_task"],
            config["env_options"],
            {},
            autolife_tools=config["autolife_tools"],
            control_limit=config.get("_control_limit"),
        )
        host = WorkerHost(module, builder=lambda *args: backend)
        host.build(config)
        backend.clock = {}
        backend.tool_overrides = {}
        try:
            if recording:
                host.record(recording, False)
            yield backend
        finally:
            host.telemetry.close()
            backend.close()

    cases = [dict(id=key, instance=key, seed=0, partition="development") for key in endpoints]
    monkeypatch.setattr(catalog, "research_cases", lambda *args: cases)
    monkeypatch.setattr(native, "open_backend", lambda config: worker("test", config["simulator"]))
    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    local = tmp_path / "local.json"
    local.write_text(
        json.dumps({"evaluation_workers": {"autolife": {"env_options": {"instance_endpoints": endpoints}}}})
    )
    sdk = Rigo(local=local)
    sdk.registry.register_harness("sensor-test", Live)
    cfg = {
        "contract": "alpha.eval/v1",
        "agent": {"harness": "sensor-test", "model": None, "toolset": NAMES},
        "environment": {"name": "autolife", "task": "mobile_push", "debug_case_ids": ["a"], "test_case_ids": ["b"]},
        "evaluation": {"mode": "research", "trials": 1, "max_debug_trials": 5, "max_controls": 15},
    }
    check = sdk.evaluation.preflight(cfg)
    assert check.ready and not records
    output = tmp_path / "run"
    report = sdk.evaluation.evaluate(cfg, output=output, expected_config_digest=check.plan.config_digest)
    assert report.status == "completed", report.tasks[0].get("error")
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    assert [r.instance for r in records] == list("aaaaab")
    assert [r["task_success"] for r in rows] == [False] * 5 + [True]
    assert [r["controls"] for r in rows] == [14, 3, 14, 14, 14, 14]
    stop = rows[1]["native_score"]["native_metrics"]
    assert stop["terminal_check"] == {"performed": False, "simulation_steps": 0, "reason": "protective_stop"}
    assert stop["task_success"] is False and stop["task_success_evaluated"] is False
    assert stop["stability_over_time_checked"] is False and stop["objects"]["fixture"]["linear_speed_m_s"] == 0.2
    assert len(records[1].actions) == 3
    assert all(len(r["videos"]) == 1 for r in rows)
    for row in rows:
        clip = output / row["videos"][0]["path"]
        assert row["videos"][0]["camera"] == "topdown_rgb" and clip.stat().st_size > 0
        clip = next((output / "trials").glob(f"*/{row['trial_id']}/video/topdown_rgb.mp4"))
        index = json.loads((clip.parent / "index.json").read_text())
        assert len(index["cameras"]["topdown_rgb"]) == row["controls"] + 1
    snapshot = json.loads(next((output / "artifacts").glob("*.json")).read_text())
    assert len(snapshot["artifact"]["session_snapshot"]["history"]) == 5
    assert sdk.evaluation.verify(output).digest == report.digest


def test_session_snapshot_is_data_and_configuration_is_strict():
    with pytest.raises(ValueError):
        code({"session_snapshot": {"history": 1}})
    with pytest.raises(ValueError):
        ContinuousTrial._initial_code({"session_snapshot": {}, "program": "pass"})
    with pytest.raises(ValueError):
        ContinuousTrial._initial_code({"session_snapshot": {"n": float("nan")}})
    with pytest.raises(ValueError):
        autolife.endpoint_options({"instance_endpoints": {"a": "alpha:1"}}, "b")
    with pytest.raises(ValueError):
        autolife.endpoint_options({"endpoint": "alpha:1", "instance_endpoints": {}}, "a")


def build(config):
    """Fixture loaded by the separate Worker interpreter only."""
    sys.modules["cap_harness.autolife"] = SimpleNamespace(AutoLifeExecutor=Executor)
    autolife.AUTOLIFE_TOOLS = (
        definitions.ToolDefinition("fixture_move", "", {}, "autolife"),
        definitions.ToolDefinition("fixture_look", "", {}, "autolife", planner=True),
    )
    return AlphaGymEnvBackend(
        lambda name, **settings: SensorEnv(settings["instance_id"], []),
        "autolife",
        "mobile_push",
        {},
        {},
        autolife_tools=True,
    )


def test_worker_terminal_is_not_a_policy_capability_and_only_steps_once(tmp_path):
    from pathlib import Path
    from time import monotonic

    from alpha_agent.rigo.runtime.worker import open_worker

    pytest.importorskip("imageio_ffmpeg")
    config = {"runtime_python": sys.executable, "source_root": str(Path(__file__).resolve().parents[2] / "sdk")}
    settings = {"directory": str(tmp_path), "level": "video", "fps": 5}
    with open_worker("tests.integration.test_portable_autolife", config, recording=settings) as worker:
        worker.reset({"id": "case", "instance": "b", "seed": 0})
        assert set(worker.capabilities) == {"fixture_look", "fixture_move"}

        def call(name, *, envelope=None, expires=None):
            return worker.execute_bounded(
                name,
                {},
                max_controls=4,
                envelope=envelope or {},
                lease={"expires_monotonic": monotonic() + 10 if expires is None else expires},
            )

        assert call("evaluate_terminal")["reason"] == "unsupported_tool"
        assert call("native_step")["reason"] == "unsupported_tool"
        assert call("fixture_move", envelope={"max_speed_mps": 1})["reason"] == "unsupported_envelope"
        assert call("fixture_move", expires=0)["reason"] == "motion_lease_expired"
        assert worker.score()["control_steps"] == 0
        assert call("fixture_move")["controls"] == 3
        assert worker.score()["scored"] is False
        score = worker.evaluate_terminal()
        assert score["control_steps"] == 14 and score["success"]
        assert worker.evaluate_terminal() == score
        assert call("fixture_move")["reason"] == "native_boundary"
    index = json.loads((tmp_path / "video" / "index.json").read_text())
    assert len(index["cameras"]["topdown_rgb"]) == 8
