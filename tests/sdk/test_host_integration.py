"""Run SDK lifecycle and component swaps against the configured PyBullet checkout."""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess

import pytest

from alpha_agent_sdk import (
    ContractError,
    HarnessConfig,
    ModelCompletion,
    ModelConfig,
    ModelReadiness,
    Rigo,
    RunConfig,
    ToolSetConfig,
)

pytestmark = [pytest.mark.sim, pytest.mark.sim_alphagym_v2]
CASE = {
    "id": "relay-10005-left_to_right-nominal",
    "seed": 10005,
    "direction": "left_to_right",
    "task_id": "left_to_right",
    "condition": "nominal",
    "group": "nominal",
    "partition": "development",
    "split": "development",
}


class CameraModel:
    """In-process, no credentials, inference server or external requests."""

    def __init__(self, revision):
        self.identity = {"model": "fixture", "revision": revision, "images": False, "tool_calls": False}
        self.requests = 0

    def preflight(self):
        return ModelReadiness(ready=True)

    def complete(self, messages, *, tools=None, tool_choice=None):
        self.requests += 1
        return ModelCompletion(text="base_0_rgb", tool_calls=[], usage={}, model="fixture")


class Focus:
    def describe(self):
        return {"vision": False, "tool_calls": False}

    def run_episode(self, episode, model, tools, *, artifact=None, settings=None):
        view = episode.observe()
        response = model.complete([{"role": "user", "content": view["observation"]["instruction"]}])
        result = episode.call("focus_view", {"camera": response.text}, observation_id=view["observation"]["id"])
        episode.finish()
        return {"stop_reason": "policy_stop", "camera_receipt": result["receipt"]["status"]}


class ReadTwice(Focus):
    def run_episode(self, episode, model, tools, *, artifact=None, settings=None):
        episode.observe()
        return super().run_episode(episode, model, tools, artifact=artifact, settings=settings)


@pytest.fixture
def configured(tmp_path, alphagym_v2):
    local = tmp_path / "sdk-local.json"
    local.write_text("{}")
    host = Rigo(local=local)
    host.registry.register_harness("test_focus", Focus(), version="1.0")
    host.registry.register_model("camera", CameraModel("v1"))
    config = RunConfig(harness=HarnessConfig("test_focus"), model=ModelConfig("camera")).to_dict()
    config["simulator"].update(alphagym_v2)
    if not alphagym_v2.get("source_commit"):
        config["simulator"]["source_commit"] = subprocess.check_output(
            ["git", "-C", alphagym_v2["source_root"], "rev-parse", "HEAD"], text=True
        ).strip()
    config["cases"] = [deepcopy(CASE)]
    preview = host.preview(config)
    assert not preview.blockers, preview.blockers
    assert [case.id for case in preview.cases] == [CASE["id"]]
    return host, config


@pytest.mark.parametrize("exception", [False, True], ids=["abandoned", "caller-error"])
def test_unfinished_sdk_episode_is_sealed_incomplete(configured, tmp_path, exception):
    host, config = configured
    path = tmp_path / "manual"
    operation = host.episode(config, case_id=CASE["id"], output=path)
    with pytest.raises(LookupError, match="caller failed") if exception else nullcontext():
        with operation as episode:
            view = episode.observe()
            call = episode.call("focus_view", {"camera": "base_0_rgb"}, observation_id=view.observation.id)
            assert call.receipt.status == "ok"
            if exception:
                raise LookupError("caller failed")
    assert operation.finished
    with pytest.raises(ContractError):
        operation.finish()
    report = host.validate(path)
    assert report.valid and not report.complete, report
    summary = host.inspect(path)
    assert not summary.complete and len(summary.turns) == 1
    assert summary.reason == ("host_error" if exception else "host_eof")
    assert summary.events["session.finished"] == 1
    assert bool(summary.events.get("infra.error")) == exception


def test_stale_observation_does_not_issue_a_second_native_command(configured, tmp_path):
    host, config = configured
    path = tmp_path / "step"
    with host.episode(config, case_id=CASE["id"], output=path) as episode:
        start = episode.observe()
        args = {"arm": "left", "width_m": 0.045}
        first = episode.call("gripper_set", args, observation_id=start.observation.id)
        assert first.receipt.status == "ok" and first.receipt.execution.controls > 0
        assert first.view.observation.id != start.observation.id
        stale = episode.call("gripper_set", args, observation_id=start.observation.id)
        assert stale.receipt.status == "rejected" and stale.receipt.reason == "stale_observation"
        assert stale.receipt.execution.controls == 0
        assert stale.view.budgets.controls == first.view.budgets.controls
        result = episode.finish(reason="operator_stop")
        assert episode.finish(reason="different_reason") is result
        assert episode.finished and result.termination_reason == "operator_stop"
        assert result.controls == first.receipt.execution.controls
        with pytest.raises(ContractError):
            episode.call("gripper_set", args, observation_id=stale.view.observation.id)
    assert episode.finish() is result
    checked = host.validate(path)
    assert checked.valid and checked.complete
    assert host.inspect(path).events["session.finished"] == 1


def test_matrix_changes_only_selected_digest_and_retains_native_score(configured, tmp_path):
    host, config = configured
    host.registry.register_harness("test_double", ReadTwice(), version="1.1")
    host.registry.register_model("camera_second", CameraModel("v2"))
    before = deepcopy(config)
    variants = {
        "swap_model": {"model": ModelConfig("camera_second")},
        "swap_harness": {"harness": HarnessConfig("test_double")},
        "swap_tools": {"tools": ToolSetConfig(include=["focus_view"])},
    }
    root = tmp_path / "matrix"
    result = host.matrix(config, output=root, variations=variants)
    assert config == before
    assert result.complete and len(result.runs) == 4
    assert result.summary.to_dict() == json.loads((root / "matrix.json").read_text())
    assert {Path(run.output).name for run in result.runs} == {"baseline", *variants}
    baseline = result.runs[0]
    evidence = {}
    for run in result.runs:
        label = Path(run.output).name
        assert len(run.episodes) == 1 and run.complete
        expected = set(variants.get(label, {}))
        assert set(run.components) == {"environment", "model", "harness", "tools"}
        changed = {key for key, value in run.components.items() if value.digest != baseline.components[key].digest}
        assert changed == expected
        assert run.components == result.summary[label].components
        episode = run.episodes[0]
        assert episode.case_id == CASE["id"] and episode.status == "completed" and episode.execution_status == "ok"
        assert episode.calls == 1 and episode.controls == 0
        assert episode.task_success is False and episode.score.success is False
        assert run.summary.native_success.count == 1 and run.summary.native_success.rate == 0
        path = root / label / "episodes" / "00000"
        report = host.validate(path)
        assert report.valid and report.complete
        manifest = json.loads((path / "manifest.json").read_text())
        evidence[label] = manifest["provenance"]
        assert evidence[label]["harness"]["model"]["revision"] == run.components.model.revision
        recorded = host.inspect(path)
        assert recorded.turns[0].receipt.status == "ok"
        assert recorded.result.score == episode.score
    for key in ("case_identity_sha256", "realized_reset_sha256", "runtime_identity_sha256"):
        assert len({cell[key] for cell in evidence.values()}) == 1
        assert len(evidence["baseline"][key]) == 64
    for key in ("tool_bindings_sha256", "tool_profile_sha256"):
        assert {label for label, cell in evidence.items() if cell[key] != evidence["baseline"][key]} == {"swap_tools"}
    assert host.registry.model("camera").requests == 3
    assert host.registry.model("camera_second").requests == 1


@pytest.mark.parametrize("drift", ["in_place", "reported"])
def test_injected_identity_drift_fails_before_dispatch(configured, tmp_path, drift):
    class DriftingCamera(CameraModel):
        def complete(self, messages, *, tools=None, tool_choice=None):
            response = super().complete(messages, tools=tools, tool_choice=tool_choice)
            if drift == "in_place":
                self.identity["revision"] = "v2"
                return response
            return ModelCompletion(**response.to_dict(), identity={**self.identity, "revision": "v2"})

    host, config = configured
    host.registry.register_model("drifting", DriftingCamera("v1"))
    config["model"]["profile"] = "drifting"
    path = tmp_path / "drift"
    outcome = host.run(config, output=path)
    assert not outcome.complete
    assert outcome.summary.native_success.count == 0
    assert len(outcome.episodes) == 1
    episode = outcome.episodes[0]
    assert episode.error == "Injected model identity changed"
    assert episode.execution_status == "infrastructure_error"
    assert episode.task_success is None and episode.calls == episode.controls == 0
    bundle = path / "episodes" / "00000"
    validated = host.validate(bundle)
    assert validated.valid and not validated.complete
    events = [json.loads(line) for line in (bundle / "events.jsonl").read_text().splitlines()]
    failure = next(event for event in events if event["kind"] == "infra.error")
    assert "ValueError: Injected model identity changed" in failure["payload"]["traceback"]
