"""Run an enabled isolated wheel through the same public CLI and SDK."""

from dataclasses import replace
import json
from tempfile import mkdtemp

import pytest

from alpha_agent_sdk import ExperimentConfigV3, Rigo
from alpha_agent.rigo.app.plugins import transport
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.interfaces.sdk import native_evaluation
from tests.sdk.test_evaluation import Backend, Tools, SCORE

pytest_plugins = ["tests.integration.test_plugin_driver"]


class CameraTools(Tools):
    specs = [{"name": "focus_view"}]

    def resolve(self, name, args):
        assert name == "focus_view" and args == {"camera": "wrist"}
        return name, args


class CameraBackend(Backend):
    def observe(self):
        return {**super().observe(), "embodiment": {"cameras": ["wrist"]}}

    def score(self):
        return {"task_success": self.controls == 1}


def test_wheel_uses_same_contract_on_cli_and_sdk(example_worker, tmp_path, monkeypatch, capsys):
    local, catalog, package = example_worker("harness")
    # The trusted fixture emulates the worker. Give every launch its own empty wheel directory.
    launch = transport.subprocess.Popen

    def fresh_workspace(*args, **kwargs):
        return launch(*args, cwd=mkdtemp(dir=tmp_path), **kwargs)

    monkeypatch.setattr(transport.subprocess, "Popen", fresh_workspace)
    monkeypatch.setattr(native_evaluation, "native_tools", lambda config: CameraTools())
    monkeypatch.setattr(native_evaluation, "NativeBackend", CameraBackend)
    config = ExperimentConfigV3(
        harness={"name": package.spec.id},
        tasks=[{"environment": "playground.franka", "task": "block_transfer", "test_case_ids": [SCORE]}],
        evaluation={"num_test_trials": 1},
    )
    sdk = Rigo(local=local).evaluation
    report = sdk.evaluate(config)
    assert report.summary.overall_sr == 1, report.tasks[0].to_dict()
    assert report.tasks[0].trials[0].outcome.extension.digest == package.digest
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(config.to_dict()))
    assert main(["--local", str(local), "eval", "--config", str(path), "--output", "batch"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["config_digest"] == report.config_digest and cli["summary"]["overall_sr"] == 1
    matrix = replace(config, evaluation={"num_test_trials": 1, "profile": "budget_matched", "budgets": [0, 2]})
    path.write_text(json.dumps(matrix.to_dict()))
    assert main(["--local", str(local), "matrix", "--config", str(path), "--output", "matrix"]) == 0
    groups = json.loads(capsys.readouterr().out)["groups"]
    assert [(group["budget"], group["summary"]["overall_sr"]) for group in groups] == [(0, 1), (2, 1)]
    catalog.set_enabled({"id": package.spec.id, "digest": package.digest, "enabled": False})
    with pytest.raises(ValueError, match="unauthorized"):
        sdk.plan(config)
