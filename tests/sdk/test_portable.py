"""Public plugin contract, native metering, migrations, frozen evidence and benchmark delegation."""

from contextlib import contextmanager
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from alpha_agent_sdk import HarnessSpecV3, ModelCompletion, Rigo, ToolAction
from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.evaluation import benchmark, native
from alpha_agent.rigo.evaluation.evidence import summarize
from alpha_agent.rigo.interfaces.sdk import migration, portable
from tests.fakes import FakeBackend


class Inventory:
    def describe(self):
        return dict(
            name="inventory",
            version=1,
            description="Cameras",
            effect="read",
            parameters={"type": "object", "additionalProperties": False},
        )

    def execute(self, context, arguments):
        assert "hidden" not in context.observation
        return {"names": sorted(context.observation["cameras"])}


class Open:
    def describe(self):
        return dict(
            name="opened",
            version=1,
            description="Open",
            effect="action",
            frame="gripper",
            units=["m"],
            requires=["gripper_set"],
            parameters={"type": "object", "additionalProperties": False},
        )

    def execute(self, context, arguments):
        return context.action("gripper_set", arm="left", width_m=0.045)


class Probe:
    def describe(self):
        return HarnessSpecV3("probe", "1", required_tools=("inventory", "opened"))

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        assert model is None
        view = trial.observe()
        assert [s["name"] for s in view["tools"]] == ["opened", "inventory"]
        obs_id = view["observation"]["id"]
        assert not trial.run_policy({"skill_program": [{"tool": "gripper_set", "args": {}}]})["started"]

        def call(tool, args, key=None, obs=obs_id):
            return trial.call(tool, args, observation_id=obs, request_id=key)["receipt"]

        assert call("gripper_set", {"arm": "left", "width_m": 0.045})["status"] == "rejected"
        assert call("inventory", {"unknown": 1})["status"] == "rejected"
        read = call("inventory", {})
        assert read["execution"]["controls"] == 0 and read["evidence"]["names"]
        assert call("opened", {}, obs="stale")["status"] == "rejected"
        first = call("opened", {}, "one")
        assert first["status"] == "ok"
        assert call("opened", {}, "one") == first
        trial.finish()
        return {}


def config():
    return {
        "contract": "alpha.eval/v1",
        "agent": {"harness": "probe", "model": None, "toolset": ["opened", "inventory"]},
        "environment": {"name": "dual_franka", "task": "block_transfer"},
        "evaluation": {"mode": "research", "trials": 1, "max_calls": 8, "max_controls": 100},
    }


class Plant(FakeBackend):
    def reset(self, case):
        observation = super().reset(case)
        self.case_identity["reset_sha256"] = "a" * 64
        return observation


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    @contextmanager
    def worker(*args, **kwargs):
        yield Plant(capabilities={"gripper_set"})

    monkeypatch.setattr(native, "open_backend", worker)
    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    local = tmp_path / "local.json"
    local.write_text("{}")
    sdk = Rigo(local=local)
    sdk.registry.register_harness("probe", Probe)
    sdk.registry.register_tool("inventory", Inventory)
    sdk.registry.register_tool("opened", Open)
    return sdk


def test_public_selection_and_accounting(sdk, tmp_path):
    service = sdk.evaluation
    raw = config()
    ready = service.preflight(raw)
    assert ready.ready and ready.components.toolset == ["opened", "inventory"]
    with pytest.raises(ValueError, match="changed since"):
        service.evaluate(raw, output=tmp_path / "changed", expected_config_digest="wrong")
    assert not (tmp_path / "changed").exists()
    folder = tmp_path / "run"
    report = service.evaluate(raw, output=folder, expected_config_digest=ready.plan.config_digest, host_run_id="a" * 32)
    trial = json.loads((folder / "trials.jsonl").read_text())
    assert report.id == "a" * 32 and report.status == "completed", trial.get("error")
    assert trial["calls"] == 5 and len(trial["tools"]) == 5
    assert trial["controls"] == trial["tools"][-1]["receipt"]["execution"]["controls"] > 0
    assert trial["model_calls"] == 0 and report.summary.official_sr is None
    assert service.verify(folder).digest == report.digest
    assert service.compare(folder, folder).paired_cases == 1
    (folder / "cases.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        service.verify(folder)


@pytest.mark.parametrize("names", [["opened", "opened"], ["unknown"], ["opened"], {}, None, "motion"])
def test_bad_selections_fail_before_trial(sdk, names):
    raw = config()
    raw["agent"]["toolset"] = names
    with pytest.raises(ValueError):
        sdk.evaluation.plan(raw)


def test_retired_harness_rejected_during_preflight(sdk):
    raw = config()
    raw["agent"]["harness"] = "agentic_libero"
    with pytest.raises(ValueError, match="agentic_libero"):
        sdk.evaluation.preflight(raw)


def test_exactly_empty_toolset(sdk, tmp_path):
    class Empty(Probe):
        def describe(self):
            return HarnessSpecV3("empty", "1")

        def run_trial(self, trial, model, tools, *, artifact, experience, settings):
            assert tools.specs == [] and trial.observe()["tools"] == []
            view = trial.observe()
            receipt = trial.call("gripper_set", {}, observation_id=view["observation"]["id"])["receipt"]
            assert receipt["status"] == "rejected"
            trial.finish()
            return {}

    sdk.registry.register_harness("empty", Empty)
    raw = config()
    raw["agent"].update(harness="empty", toolset=[])
    report = sdk.evaluation.evaluate(raw, output=tmp_path / "none")
    assert report.status == "completed" and report.summary.controls == 0


def test_registry_isolation_and_duplicate(sdk):
    with pytest.raises(ValueError):
        sdk.registry.register_tool("inventory", Inventory)
    with pytest.raises(ValueError):
        sdk.registry.register_tool("gripper_set", Inventory)
    with pytest.raises(ValueError):
        sdk.registry.register_harness("probe", Probe)
    assert "inventory" not in {s.name for s in Rigo().registry.tools()}
    assert "probe" not in Rigo().registry.harnesses()


def test_plugin_cannot_choose_another_primitive(sdk):
    from alpha_agent.rigo.evaluation.selection import SelectedTools

    base = SimpleNamespace(digest="fake", specs=[{"name": "gripper_set", "parameters": {"type": "object"}}])

    class Invalid(Open):
        def execute(self, context, arguments):
            return ToolAction("native_step", {})

    tools = SelectedTools(["opened"], base, {"opened": Invalid()})
    worker = SimpleNamespace(observe=lambda: {"observation": {"id": "now"}})
    assert tools.dispatch(worker, "opened", {}, "now", {}, {})["status"] == "rejected"

    class Crash(Open):
        def execute(self, context, arguments):
            raise RuntimeError("private error")

    tools = SelectedTools(["opened"], base, {"opened": Crash()})
    receipt = tools.dispatch(worker, "opened", {}, "now", {}, {})
    assert receipt["status"] == "error" and "private" not in str(receipt)


class ExampleModel:
    identity = {"model": "sample", "tool_calls": True, "images": False}

    def preflight(self):
        return {"ready": False, "reason": "offline"}

    def complete(self, messages, *, tools=None, tool_choice=None):
        return ModelCompletion(identity=self.identity, text="example", tool_calls=[], usage={})


def test_models_and_readiness(sdk):
    raw = config()
    sdk.registry.register_model("one", ExampleModel)
    raw["agent"]["model"] = "one"
    with pytest.raises(ValueError, match="offline"):
        sdk.evaluation.preflight(raw, probe=True)
    raw["agent"]["harness"] = "capx"
    with pytest.raises(ValueError, match="images"):
        sdk.evaluation.plan(raw)
    model = portable.BoundModel(ExampleModel(), deepcopy(ExampleModel.identity), ["inventory"])
    assert model.complete([]).text == "example"
    for name in ("opened", "revise", "run_skill"):
        with pytest.raises(ValueError, match="unselected"):
            model.complete([], tools=[{"name": name}])
    model._model.identity = {"model": "changed"}
    with pytest.raises(ValueError, match="identity"):
        model.complete([])


def test_migration(sdk, tmp_path):
    old = {
        "contract": "rigo.harness/v3",
        "harness": {"name": "cap"},
        "model": "test",
        "tools": "motion",
        "tasks": [{"environment": "dual_franka", "task": "block_transfer"}],
        "evaluation": {"num_test_trials": 1},
    }
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"api_models": {"test": {"model": "sample", "base_url": "http://localhost:1234"}}}))
    new = migration.migrate(old, local)
    assert new["agent"]["toolset"] == ["focus_view", "gripper_set"]
    assert migration.diff(old, new, local) == {}
    with pytest.raises(ValueError, match="Studio"):
        migration.migrate({**old, "backend": "studio"}, local)


@pytest.mark.parametrize("key", ["max_calls", "trials", "max_controls", "max_debug_trials", "profile"])
def test_native_rules_are_fixed(key):
    raw = config()
    raw["evaluation"] = {"mode": "benchmark", key: 1}
    with pytest.raises(ValueError, match="Unknown"):
        portable.parse(raw)


def test_step_only(sdk, tmp_path, monkeypatch):
    class Step(Probe):
        def describe(self):
            return HarnessSpecV3("step", "1", supports_step=True)

        def step_policy(self, model, tools):
            assert not tools and model is None
            return lambda obs, info, spec: obs["position"]

    calls = []

    def run(environment, policy, **options):
        calls.append(policy({"position": [0, 1]}, {}, None))
        return {"trials": [{"case_id": "one", "completed": True, "success": True}], "official_sr": 1.0}

    monkeypatch.setattr(benchmark, "run", run)
    monkeypatch.setattr(benchmark, "preflight", lambda env: None)
    monkeypatch.setattr(benchmark, "plan", lambda env: {"cases": [{"case_id": "one"}]})
    sdk.registry.register_harness("step", Step)
    raw = config()
    raw.update(environment={"name": "dual_franka", "protocol": "example"}, evaluation={"mode": "benchmark"})
    with pytest.raises(ValueError, match="step_policy"):
        sdk.evaluation.plan(raw)
    raw["agent"].update(harness="step", toolset=[])
    report = sdk.evaluation.evaluate(raw, output=tmp_path / "formal")
    assert calls == [[0, 1]] and report.summary.official_sr == 1.0


def test_incomplete_and_repeated_attempts():
    cases = [{"case_id": "a"}, {"case_id": "b"}]
    attempts = [
        {"case_id": "a", "completed": True, "success": True},
        {"case_id": "b", "completed": False, "success": False},
    ]
    stats = summarize(cases, attempts, 1.0)
    assert (stats["coverage"], stats["completed_sr"], stats["planned_success_lower_bound"]) == (0.5, 1, 0.5)
    assert stats["official_sr"] is None
    attempts.extend(
        [{"case_id": "b", "completed": True, "success": False}, {"case_id": "b", "completed": True, "success": True}]
    )
    stats = summarize(cases, attempts)
    assert stats["completed"] == 2 and stats["successful"] == 1


def test_factories_with_noncopyable_resources_and_offline_checks(sdk, tmp_path):
    from threading import Lock

    opened = []
    checked = []

    class WithLock(Inventory):
        def __init__(self):
            self.lock = Lock()
            opened.append(self)

        def describe(self):
            return {**super().describe(), "name": "exclusive"}

        def preflight(self):
            checked.append(self)

    class Read(Probe):
        def describe(self):
            return HarnessSpecV3("read", "1")

        def run_trial(self, trial, model, tools, *, artifact, experience, settings):
            obs = trial.observe()["observation"]["id"]
            assert trial.call("exclusive", {}, observation_id=obs)["receipt"]["status"] == "ok"
            trial.finish()
            return {}

    sdk.registry.register_harness("read", Read)
    sdk.registry.register_tool("exclusive", WithLock)
    opened.clear()
    raw = config()
    sdk.evaluation.plan(raw)
    assert opened == []
    raw["agent"].update(harness="read", toolset=["exclusive"])
    sdk.evaluation.plan(raw)
    assert checked == []
    report = sdk.evaluation.evaluate(raw, output=tmp_path / "run")
    assert len(checked) == 1 and opened[-1] is not checked[-1]
    assert report.status == "completed"


def test_formal_settings_and_native_evidence(sdk, tmp_path, monkeypatch):
    class Step(Probe):
        def describe(self):
            return HarnessSpecV3(
                "step",
                "1",
                supports_step=True,
                default_settings={"limit": 5},
                settings_schema={"type": "object", "properties": {"limit": {"type": "integer"}}},
            )

        def step_policy(self, model, tools, *, settings):
            assert settings == {"limit": 5}
            return lambda obs, info, spec: 0

    result = {"trials": [{"case_id": "one", "completed": True, "success": True}], "official_sr": 1.0}
    monkeypatch.setattr(benchmark, "run", lambda *a, **kw: deepcopy(result))
    monkeypatch.setattr(benchmark, "verify", lambda env, output: deepcopy(result))
    monkeypatch.setattr(benchmark, "preflight", lambda env: None)
    monkeypatch.setattr(benchmark, "plan", lambda env: {"cases": [{"case_id": "one"}]})
    sdk.registry.register_harness("step", Step)
    raw = config()
    raw.update(environment={"name": "dual_franka", "protocol": "example"}, evaluation={"mode": "benchmark"})
    raw["agent"].update(harness="step", toolset=[])
    path = tmp_path / "formal"
    sdk.evaluation.evaluate(raw, output=path)
    assert sdk.evaluation.verify(path).summary.official_sr == 1
    result["trials"][0]["success"] = False
    with pytest.raises(ValueError, match="native evidence"):
        sdk.evaluation.verify(path)
    monkeypatch.setattr(Step, "step_policy", lambda self, model, tools: None)
    with pytest.raises(ValueError, match="settings"):
        sdk.evaluation.preflight(raw)


@pytest.mark.parametrize(
    "field", ["endpoint", "reset_timeout", "source_root", "config_root", "robosuite_root", "timeout"]
)
def test_worker_options_are_local_only(field):
    raw = config()
    raw["environment"]["env_options"] = {field: "override"}
    with pytest.raises(ValueError, match="local"):
        portable.parse(raw)


@pytest.mark.parametrize(
    "suffix,body",
    [
        ("yaml", "agent:\n  toolset: []\n  toolset: [hidden]\n"),
        ("json", '{"agent":{"toolset":[],"toolset":["hidden"]}}'),
    ],
)
def test_duplicate_permission_fields_are_invalid(sdk, tmp_path, suffix, body):
    source = tmp_path / f"experiment.{suffix}"
    source.write_text(body)
    with pytest.raises(ValueError, match="unique string"):
        sdk.evaluation.plan(source)


def test_worker_interpreter_normalizes_directory_but_keeps_venvs_distinct(monkeypatch, tmp_path):
    from alpha_agent.rigo.core import installed

    pin = {"version": "paired"}
    host = tmp_path / "bin" / "python"
    host.parent.mkdir()
    host.symlink_to(installed.sys.executable)
    other = tmp_path / "other" / "python"
    other.parent.mkdir()
    other.symlink_to(installed.sys.executable)
    monkeypatch.setattr(installed, "installed_alphagym_identity", lambda: pin)
    monkeypatch.setattr(installed.sys, "executable", str(host))
    config = {"runtime_python": str(host.parent / ".." / "bin" / "python"), "source_distribution": pin}
    assert installed.verify_installed_alphagym(config) == pin
    with pytest.raises(ValueError, match="paired host"):
        installed.verify_installed_alphagym({**config, "runtime_python": str(other)})
