"""Public SDK smoke and configuration contract, safe without a simulator checkout."""

import asyncio
import json
from pathlib import Path

import pytest

from alpha_agent_sdk import Budget, ContractError, ModelConfig, Rigo, RunConfig, ToolSetConfig

CASE = "relay-10005-left_to_right-nominal"


def test_resolve_without_worker_or_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "local.json"
    local.write_text("{}")
    host = Rigo(local=local)
    plan = host.preview(RunConfig(), case_ids=[CASE])
    assert [case.id for case in plan.cases] == [CASE]
    assert plan.episodes[0].budgets.max_controls == 1600
    assert RunConfig().harness.kind == "cap"
    assert "agentic_libero" not in host.registry.harnesses()
    assert plan.components["tools"].capabilities == ["focus_view", "project_target", "ee_move", "gripper_set"]
    assert any("commercial-vlm" in b for b in plan.blockers)
    assert not host.doctor(RunConfig()).ready
    assert len(host.registry.tools()) == 22
    assert host.registry.models() == []
    assert list(tmp_path.iterdir()) == [local]


def test_component_isolation_and_wire_format():
    host = Rigo()
    config = RunConfig()
    before = config.to_dict()
    a = host.preview(config)
    b = host.preview(RunConfig(model=ModelConfig("different")))
    c = host.preview(RunConfig(tools=ToolSetConfig(include=["focus_view"])))
    assert [k for k in a.components if a.components[k] != b.components[k]] == ["model"]
    assert [k for k in a.components if a.components[k] != c.components[k]] == ["tools"]
    assert before == config.to_dict()
    assert config.to_dict()["tools"] == {"profile": "matched-arm"}
    assert len(json.dumps(a.to_dict())) > 0
    path = Path(__file__).parents[2] / "examples/quickstart/franka.json"
    assert host.preview(path).cases == a.cases


def test_refuse_unsafe_or_ambiguous_inputs(tmp_path):
    host = Rigo()
    with pytest.raises(ValueError):
        host.preview(RunConfig(budget=Budget(max_calls=0)))
    with pytest.raises(ValueError):
        host.preview(RunConfig(), case_ids=["unknown"])
    with pytest.raises(ValueError):
        host.preview(RunConfig(), case_ids=[])
    with pytest.raises(ValueError):
        host.matrix(
            RunConfig(), variations={"bad": {"model": ModelConfig(), "tools": ToolSetConfig()}}, output=tmp_path / "new"
        )
    with pytest.raises(ValueError):
        host.matrix(RunConfig(), variations={"../escape": {"model": ModelConfig()}}, output=tmp_path / "new")
    config = RunConfig().to_dict()
    with pytest.raises(ValueError, match="agentic_libero"):
        host.preview({**config, "harness": {"kind": "agentic_libero"}})
    config["simulator"]["env_id"] = "real.yam"
    with pytest.raises(ValueError):
        host.episode(config, output=tmp_path / "new", case_id=CASE)
    config["runtime"]["simulation"] = False
    with pytest.raises(ValueError):
        host.run(config, output=tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_manual_scope_and_station_boundary(tmp_path):
    host = Rigo()
    manual = host.episode(RunConfig(), case_id=CASE, output=tmp_path / "manual")
    with pytest.raises(ContractError):
        manual.observe()
    manual.close()
    with pytest.raises(ContractError):
        manual.__enter__()
    assert not (tmp_path / "manual").exists()
    with pytest.raises(ValueError):
        asyncio.run(host.stations.observe({}, episodes=3, output=tmp_path / "station"))
    assert not hasattr(host.stations, "step")


def test_scoped_registration_and_no_implicit_probe(tmp_path):
    from alpha_agent_sdk import HarnessConfig, ModelReadiness
    from examples.harnesses.hosted import InspectCamera

    class LocalModel:
        identity = {"model": "test", "revision": "v1", "images": False, "tool_calls": False}
        probes = 0

        def preflight(self):
            self.probes += 1
            return ModelReadiness(ready=True)

        def complete(self, *args, **kwargs):
            raise AssertionError("Unexpected model request")

    stub = LocalModel()
    host = Rigo()
    host.registry.register_model("local-test", stub)
    host.registry.register_harness("inspect_camera", InspectCamera(), version="1.0")
    assert host.registry.model("local-test") is stub
    config = RunConfig(harness=HarnessConfig("inspect_camera"), model=ModelConfig("local-test"))
    plan = host.preview(config)
    assert plan.components["harness"].version == "1.0" and plan.components["model"].revision == "v1"
    assert plan.checks[-1].passed and stub.probes == 0
    host.doctor(config, probe_models=True)
    assert stub.probes == 1
    assert "inspect_camera" not in Rigo().registry.harnesses()
    for reserved in ("cap", "agentic_libero"):
        with pytest.raises(ContractError):
            host.registry.register_harness(reserved, InspectCamera(), version="1.0")


def test_static_providers_and_host_budget():
    host = Rigo()
    with pytest.raises(ValueError, match="provider"):
        host.preview(RunConfig(tools=ToolSetConfig(include=["segment"])))
    with pytest.raises(ValueError):
        host.preview(RunConfig(), case_ids=())
    plan = host.preview(RunConfig(budget=Budget(max_controls=23)))
    assert plan.episodes[0].budgets.max_controls == 23
    assert plan.components["tools"].name == "matched-arm"
