"""Local CAP uses an optional binding and the same V3 host, never an HTTP fallback."""

import json
from dataclasses import replace
from types import SimpleNamespace
import sys

import pytest

from alpha_agent_sdk import ExperimentConfigV3, HarnessSpecV3, Rigo
from alpha_agent.rigo.app.config import local_settings
from alpha_agent.rigo.backends import cap
from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.evaluation.evidence import verify
from alpha_agent.rigo.evaluation.v3.adapters import builtin_factories
from alpha_agent.rigo.evaluation.v3.config import plan_experiment
from alpha_agent.rigo.evaluation.v3.registry import factories
from alpha_agent.rigo.interfaces.cli import main, standalone
from alpha_agent.rigo.interfaces.sdk import portable, trial_evaluation
from tests.integration.test_v3_trial_engine import Backend, Method, run

TASK = {"environment": "libero-pro", "task": "fixture:0"}
BASE = ExperimentConfigV3(
    backend="cap",
    harness={"name": "fixture"},
    tasks=[TASK],
    evaluation={"num_test_trials": 1},
)
ALPHA = {
    "contract": "alpha.eval/v1",
    "agent": {"harness": "fixture", "model": None, "toolset": []},
    "environment": {"name": TASK["environment"], "task": TASK["task"]},
    "evaluation": {"mode": "research", "trials": 1},
}


class FixtureMethod(Method):
    def describe(self):
        return HarnessSpecV3(
            "fixture",
            "1",
            supported_environments=("libero-pro", "robocasa"),
            settings_schema={"type": "object", "properties": {"turns": {"type": "integer"}}},
            default_settings={"turns": 8},
            experience_format="aspire-markdown",
        )


def _binding(request, *, local, registry, config, check, probe):
    """Replace only the optional worker package. Exercise real planning, execution and evidence I/O."""
    assert request["backend"] == "cap"
    assert registry._local == local
    plan = plan_experiment(request, factories=factories(registry.methods))
    plan["components"] = {"environment": {"env_id": "libero-pro"}}
    for task in plan["tasks"]:
        for case in task["test_cases"]:
            case["case_id"] = f"case-{case['seed']}"

    def execute(root, emit, cancelled):
        (root / "video.mp4").write_bytes(b"test media")
        return run(FixtureMethod, plan, emit=emit, cancelled=cancelled, experience={"note": request.get("experience")})

    return portable.Resolved(
        config or request,
        plan,
        plan["components"],
        execute if check else None,
        request_state=local_settings(local)[1].parent / "state",
    )


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "local.json"
    machine.write_text(json.dumps({"evaluation_backends": {"libero-pro": "cap"}}))
    monkeypatch.setenv("RIGO_LOCAL_CONFIG", str(machine))
    monkeypatch.setattr(trial_evaluation.StudioClient, "__init__", lambda *_a, **_k: pytest.fail("Contacted Studio"))
    monkeypatch.setitem(sys.modules, "cap_harness.integration.rigo.local", SimpleNamespace(resolve=_binding))
    monkeypatch.setattr(Backend, "close", lambda self: {"videos": [{"url": "video.mp4"}]})
    monkeypatch.setattr("alpha_agent.rigo.evaluation.v3.registry.trusted", lambda *_: {"fixture": FixtureMethod})
    return Rigo(local=machine).evaluation


@pytest.mark.parametrize("environment", ["libero-pro", "robocasa"])
def test_local_sdk_cli_without_studio(local, tmp_path, monkeypatch, capsys, environment):
    config = replace(BASE, tasks=[{**TASK, "environment": environment}], id="fixed")
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config.to_dict()))
    plan = local.plan(config)
    assert local.preflight(config).plan.to_dict() == plan.to_dict()
    for arg in ("--dry-run", "--preflight"):
        assert main(["eval", "--config", str(path), arg]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data.get("plan", data) == plan.to_dict()
    assert not (tmp_path / "outputs").exists()
    with pytest.raises(ValueError, match="changed since preflight"):
        local.evaluate(config, expected_config_digest="wrong")
    folder = tmp_path / "cli"
    assert main(["eval", "--config", str(path), "--output", str(folder)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["backend"] == "cap"
    assert local.verify(folder).summary.test_sr == 1
    other = tmp_path / "independent-script"
    other.mkdir()
    monkeypatch.chdir(other)
    assert local.evaluate(config).digest == report["digest"]
    assert not (other / "outputs").exists()
    assert len(list((tmp_path / "state/.requests").glob("*.json"))) == 1
    assert local.compare(folder, folder).paired_cases == 1
    (folder / "video.mp4").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        local.evaluate(config)


def test_discovery_authorization_and_required_tools():
    assert {"aspire-native", "sym-ex-native", "rax-live"}.isdisjoint(builtin_factories())
    spec = builtin_factories()["aspire"]().describe()
    assert spec.layout_protocol == "aspire" and spec.experience_format == "aspire-markdown"
    spec = replace(FixtureMethod().describe(), required_tools=("inspect",))
    assert spec.layout_protocol is None
    spec.require_tools(["inspect"])
    with pytest.raises(ValueError, match="Missing required tools"):
        spec.require_tools([])


def test_routing_never_falls_back():
    cfg = replace(BASE, backend=None).to_dict()
    assert cap.route(cfg, {}) == "studio"
    assert cap.route(cfg, {}, portable=True) == "native"
    assert cap.route(BASE.to_dict(), {}) == "cap"
    machine = {"evaluation_backends": {"libero-pro": "cap"}}
    assert cap.route(cfg, machine) == "cap"
    assert cap.route({**cfg, "studio_url": "http://localhost"}, machine) == "studio"
    assert cap.route({**cfg, "backend": "native"}, machine) == "native"
    with pytest.raises(ValueError, match="studio_url"):
        cap.route({**BASE.to_dict(), "studio_url": "http://localhost"}, machine)
    with pytest.raises(ValueError, match="requires libero-pro"):
        cap.route({**BASE.to_dict(), "tasks": [{"environment": "libero_pro"}]}, machine)


def test_portable_effective_settings_and_experience(local, tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    for root, turns, library in [(left, 8, "a"), (right, 16, "b")]:
        config = {
            **ALPHA,
            "agent": {**ALPHA["agent"], "experience": library, "settings": {"turns": turns}},
        }
        ready = local.preflight(config)
        assert ready.plan.backend == "cap"
        report = local.evaluate(config, output=root)
        assert report.status == "completed"
        assert report.summary.total_online_s == report.native_summary.total_online_s
        assert local.verify(root).digest == report.digest
    diff = local.compare(left, right)
    assert diff.paired_cases == 0 and diff.undeclared_changes == ["experience", "settings"]
    assert local.compare(left, right, variables=["settings"]).paired_cases == 0
    assert local.compare(left, right, variables=["settings", "experience"]).paired_cases == 1
    with pytest.raises(ValueError, match="Unknown comparison"):
        local.compare(left, right, variables=["resets"])


def test_standalone_verification_recounts(local, tmp_path):
    folder = tmp_path / "raw"
    data = local.evaluate(BASE, output=folder).to_dict()
    data["tasks"][0]["trials"][0]["task_success"] = False
    data["digest"] = fingerprint({k: v for k, v in data.items() if k not in {"output", "digest"}})
    (folder / "report.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Task summary"):
        verify(folder)


def test_portable_request_receipts(local, tmp_path):
    folder = tmp_path / "portable"
    key = "1" * 32
    report = local.evaluate(ALPHA, host_run_id=key, output=folder)
    assert local.evaluate(ALPHA, host_run_id=key, output=tmp_path / "other").digest == report.digest
    changed = {**ALPHA, "agent": {**ALPHA["agent"], "settings": {"turns": 16}}}
    with pytest.raises(ValueError, match="different configuration"):
        local.evaluate(changed, host_run_id=key, output=folder)
    (folder / "report.json").unlink()
    with pytest.raises(RuntimeError, match="interrupted"):
        local.evaluate(ALPHA, host_run_id=key, output=folder)
    assert not (tmp_path / "other").exists()


def test_cli_displays_local_preflight_error(local, tmp_path, monkeypatch, capsys):
    config = tmp_path / "bad.json"
    config.write_text(json.dumps(BASE.to_dict()))
    monkeypatch.setattr(sys, "argv", ["rigo", "eval", "--config", str(config), "--preflight"])

    def invalid(*args, **kwargs):
        raise ValueError("Unknown CAP experience library")

    monkeypatch.setattr(sys.modules["cap_harness.integration.rigo.local"], "resolve", invalid)
    assert standalone() == 2
    assert capsys.readouterr().err.strip() == "rigo: Unknown CAP experience library"


def test_verification_recomputes_budget_summary(local, tmp_path):
    folder = tmp_path / "changed"
    data = local.evaluate(BASE, output=folder).to_dict()
    data["groups"][0]["summary"]["overall_sr"] = 0
    data["digest"] = fingerprint({k: v for k, v in data.items() if k not in {"output", "digest"}})
    (folder / "report.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Budget summary"):
        verify(folder)
