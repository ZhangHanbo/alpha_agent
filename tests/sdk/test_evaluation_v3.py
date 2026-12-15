"""Portable Task and Trial entry points use the same host and effective settings."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from alpha_agent_sdk import (
    ContractError,
    ExperimentConfigV3,
    ExperimentReportV3,
    HARNESS_V3,
    HarnessSpecV3,
    Rigo,
    StudioClient,
    TrialResultV3,
)
from alpha_agent.rigo.evaluation.v3.config import plan_experiment
from alpha_agent.rigo.evaluation.v3.registry import factories
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.interfaces.sdk import native_evaluation
from tests.sdk.test_evaluation import Backend, Tools, PREPARE, SCORE

TASK = {"environment": "playground.franka", "task": "block_transfer"}
BASE = ExperimentConfigV3(
    harness={"name": "minimal"},
    tasks=[{**TASK, "test_case_ids": [SCORE], "debug_case_ids": [PREPARE]}],
    evaluation={"num_test_trials": 1},
)


class Minimal:
    def describe(self):
        return HarnessSpecV3("minimal", "1", default_debug_trials=2, supports_debugging=True)

    def debug_task(self, task, model, tools, *, experience, settings):
        def callback(trial):
            trial.observe()
            return {"program_ok": True}

        task.run_debug_trial(callback)
        task.run_debug_trial(callback, initialization="repeat")
        return {"program": "pass"}

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        assert not hasattr(trial, "reset")
        assert "revisions" not in trial.remaining_budget
        trial.observe()
        return {"program_ok": True}


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(native_evaluation, "native_tools", lambda config: Tools())
    monkeypatch.setattr(native_evaluation, "NativeBackend", Backend)
    local = tmp_path / "local.json"
    local.write_text("{}")
    client = Rigo(local=local)
    client.evaluation.registry.register(Minimal)
    return client.evaluation


def test_sdk_schedule_and_verified_history(host, tmp_path):
    assert any(spec.name == "minimal" and spec.default_debug_trials == 2 for spec in host.harnesses())
    assert host.plan(BASE).tasks[0].test_cases[0].id == SCORE
    assert not (tmp_path / "outputs").exists()
    report = host.evaluate(BASE)
    assert isinstance(report, ExperimentReportV3)
    assert report.status == "completed", report.tasks[0].get("error")
    task = report.tasks[0]
    assert all(isinstance(t, TrialResultV3) for t in task.trials)
    assert [t.case_id for t in task.trials] == [PREPARE, PREPARE, SCORE]
    assert [t.role for t in task.trials] == ["debug", "debug", "test"]
    assert report.summary.total_trials == 3 and report.summary.overall_sr == 0
    root = Path(report.output)
    assert json.loads((root / "report.json").read_text()) == report.to_dict()
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert sum(event["type"] == "trial.completed" for event in events) == 3
    (tmp_path / "local.json").write_text(
        json.dumps(
            {
                "v3_artifacts": {"frozen": str(root / "artifacts" / f"{task.artifact}.json")},
            }
        )
    )
    reuse = replace(BASE, tasks=[{**TASK, "test_case_ids": [SCORE], "artifact": "frozen"}])
    cached = host.evaluate(reuse)
    assert cached.summary.debug_trials == 2
    assert cached.tasks[0].deployment.debug_trials == 0
    assert cached.tasks[0].history_status == "known"
    assert cached.tasks[0].trials[0].historical is True
    direct = host.evaluate(replace(reuse, evaluation={"profile": "direct", "num_test_trials": 1}))
    assert direct.tasks[0].history_status == "over_budget"
    assert not direct.summary.rankable


def test_no_legacy_quota_or_invalid_method_shape(host):
    with pytest.raises(ValueError, match="V3"):
        host.evaluate(BASE, revision_limits=[0, 2])

    class Wrong(Minimal):
        def run_trial(self, trial):
            pass

    with pytest.raises(ContractError, match="run_trial"):
        host.registry.register(Wrong)


@pytest.mark.parametrize(
    ("method", "budget"),
    [
        ("aspire", 6),
        ("rax", 2),
        ("cap", 0),
        ("capx", 0),
        ("rpent", 0),
        ("rax-online", 0),
        ("sym-ex", 0),
    ],
)
def test_method_defaults_seeded_plan(method, budget):
    data = ExperimentConfigV3(harness={"name": method}, tasks=[{"environment": "libero-pro", "task": "task:0"}])
    plan = plan_experiment(data.to_dict(), factories=factories())
    assert plan["evaluation"]["max_debug_trials"] == budget
    assert len(plan["tasks"][0]["test_cases"]) == 5
    assert len(plan["tasks"][0]["debug_cases"]) == budget


def test_retired_method_is_not_available_for_a_new_experiment(host):
    class Impostor(Minimal):
        def describe(self):
            return HarnessSpecV3("agentic_libero", "4")

    assert "agentic_libero" not in factories()
    assert all(spec.name != "agentic_libero" for spec in host.harnesses())
    with pytest.raises(ContractError, match="retired"):
        host.registry.register(Impostor)
    with pytest.raises(ValueError, match="agentic_libero"):
        host.plan(replace(BASE, harness={"name": "agentic_libero"}))
    assert not Path("outputs").exists()


def test_config_and_layout_validation(host):
    for patch in [
        {"evaluation": {"num_test_trials": 0}},
        {"evaluation": {"max_debug_trials": -1}},
        {"evaluation": {"profile": "budget_matched", "budgets": [0, 0]}},
        {"evaluation": {"sequential": True}},
        {"evaluation": {"revision_limits": [0, 2]}},
        {"tasks": [{**TASK, "test_case_ids": [SCORE], "debug_case_ids": [SCORE]}]},
        {"tasks": [{**TASK, "test_case_ids": [SCORE, SCORE]}], "evaluation": {"num_test_trials": 2}},
        {"tasks": [{"environment": "real.arm", "task": "no"}]},
        {"limits": {"max_controls": True}},
        {"limits": {"max_task_wall_s": -1}},
        {"harness": {"name": "aspire", "settings": {"max_attempts": 0}}},
        {"harness": {"name": "minimal", "settings": {"rsi": {"revision_limits": [100]}}}},
        {"harness": {"name": "any.module:factory"}},
    ]:
        with pytest.raises(ValueError):
            host.plan({**BASE.to_dict(), **patch})


def test_cli_matrix_and_sdk_resolve_same_defaults(host, tmp_path, capsys):
    source = tmp_path / "schedule.json"
    config = ExperimentConfigV3(
        harness={"name": "capx", "settings": {"max_turns": 4}},
        tasks=[TASK],
        evaluation={"profile": "budget_matched", "budgets": [0, 2], "num_test_trials": 2},
    )
    source.write_text(json.dumps(config.to_dict()))
    sdk = host.plan(source)
    assert sdk.harness.settings.max_turns == 4
    for command in ("eval", "matrix"):
        assert main([command, "--config", str(source), "--dry-run", "--output", "unused"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["config_digest"] == sdk.config_digest
    assert not (tmp_path / "unused").exists()


def test_studio_client_preserves_v2_and_supports_v3_urls(transport):
    requests, replies = transport
    client = StudioClient()
    replies.extend(
        [
            {"harnesses": []},
            {"id": "plan"},
            {"id": "x"},
            {"tasks": [{"id": "t"}]},
            {"id": "t"},
            {"trials": [{"id": "r"}]},
            {"id": "r"},
            b'id: 2\ndata: {"seq": 2}\n\n',
            {"status": "incomplete"},
            {"status": "incomplete"},
            {"id": "x", "summary": {"overall_sr": None}},
        ]
    )
    assert client.v3.harnesses.list() == []
    data = ExperimentConfigV3(id="x", harness={"name": "cap"}, tasks=[TASK], artifact="candidate")
    assert client.plan(data)["id"] == "plan"
    job = client.evaluate(data)
    assert job.tasks() == [{"id": "t"}]
    assert client.task("t") == {"id": "t"}
    assert client.trials("t") == [{"id": "r"}]
    assert client.trial("r") == {"id": "r"}
    assert list(job.events(after=1)) == [{"seq": 2}]
    assert job.wait().summary() == {"overall_sr": None}
    assert requests[2][2]["tasks"][0]["artifact"] == "candidate"
    assert all(r[1].startswith("/api/v3/") for r in requests)
    assert client.version == "v2" and client.v3.version == "v3"
    assert requests[2][2]["contract"] == HARNESS_V3


def test_native_request_recovers_prior_report_and_rejects_mutation(host, tmp_path):
    config = replace(BASE, id="fixed-request")
    report = host.evaluate(config)
    assert host.evaluate(config, output=tmp_path / "other").digest == report.digest
    assert not (tmp_path / "other").exists()
    with pytest.raises(ValueError, match="different configuration"):
        host.evaluate(replace(config, limits={"max_wall_s": 5}))
    (Path(report.output) / "report.json").unlink()
    with pytest.raises(RuntimeError, match="interrupted"):
        host.evaluate(config)


def test_sdk_factory_rejects_configured_identity_change(host):
    with pytest.raises(ValueError, match="does not match"):
        host.registry.evaluate("minimal", {"harness": {"name": "other"}})
    result = host.registry.evaluate(
        "minimal",
        {"tasks": [TASK], "evaluation": {"num_test_trials": 1, "profile": "direct"}},
        backend_factory=lambda case: Backend({"backend": "alphagym", "tools": "matched-arm"}, Tools(), None),
        model_factory=lambda: None,
        tools=Tools(),
        resolve_cases=lambda *args: {"test_cases": [{"id": "only", "seed": 9}], "debug_cases": []},
    )
    assert result["summary"]["total_trials"] == 1


def test_relay_directions_are_aliases_of_the_same_realized_layout(host):
    plan = host.plan(ExperimentConfigV3(harness={"name": "minimal"}, tasks=[TASK]))
    rows = plan.tasks[0].test_cases + plan.tasks[0].debug_cases
    assert len({case.seed for case in rows}) == len(rows)
    other = SCORE.replace("left_to_right", "right_to_left")
    task = {**TASK, "test_case_ids": [SCORE], "debug_case_ids": [other]}
    with pytest.raises(ValueError, match="disjoint"):
        host.plan(replace(BASE, tasks=[task]))


@pytest.mark.sim_alphagym_v2
def test_real_relay_resets_are_individually_scored_and_recorded(tmp_path, alphagym_v2):
    import subprocess
    from examples.evaluation.trials import InspectTrial, example

    root = alphagym_v2["source_root"]
    commit = (
        alphagym_v2.get("source_commit")
        or subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    )
    local = tmp_path / "rigo.local.json"
    local.write_text(
        json.dumps(
            {
                "alphagym_root": root,
                "alphagym_source_commit": commit,
                "alphagym_allow_dirty": alphagym_v2.get("allow_dirty", False),
                "alphagym_python": alphagym_v2["runtime_python"],
            }
        )
    )
    host = Rigo(local=local)
    host.evaluation.registry.register(InspectTrial)
    _, config = example()
    result = host.evaluation.evaluate(config, output=tmp_path / "experiment")
    assert result.status == "completed"
    rows = result.tasks[0].trials
    assert [row.role for row in rows] == ["debug", "test", "test"]
    assert len({row.reset_digest for row in rows}) == 3
    assert all(row.task_success is False for row in rows)
    for row in rows:
        assert row.videos and all((Path(result.output) / clip.path).stat().st_size for clip in row.videos)


def test_public_json_schema_and_effective_settings():
    from dataclasses import fields
    from jsonschema import Draft202012Validator

    spec = factories()["capx"]().describe()
    schema = ExperimentConfigV3.schema(spec)
    Draft202012Validator.check_schema(schema)
    assert set(schema["properties"]) == {f.name for f in fields(ExperimentConfigV3)}
    defaults = schema["properties"]["harness"]["properties"]["settings"]["default"]
    assert defaults["max_turns"] == 3
    request = ExperimentConfigV3(harness={"name": spec.name}, tasks=[TASK]).to_dict()
    Draft202012Validator(schema).validate(request)
    request["tasks"][0]["environment"] = "real.arm"
    assert not Draft202012Validator(schema).is_valid(request)
