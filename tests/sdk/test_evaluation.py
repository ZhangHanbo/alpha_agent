"""The public v2 facade drives the real scheduler with a deterministic simulated port."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from alpha_agent_sdk import (
    ContractError,
    ExperimentConfig,
    ExperimentReport,
    HARNESS_V2,
    HarnessRegistry,
    HarnessSpec,
    PreparationResult,
    RecoveryRecord,
    RevisionRecord,
    Rigo,
    TrialResult,
)
from alpha_agent.rigo.interfaces.sdk import native_evaluation
from examples.evaluation.paired import GripperCheck, WidthModel, paired
from examples.harnesses.hosted import InspectCamera

PREPARE = "relay-10005-left_to_right-nominal"
SCORE = "relay-10000-left_to_right-nominal"
OTHER = "relay-10000-right_to_left-nominal"
CONFIG = ExperimentConfig(harness="gripper_check", model="width")


class Tools:
    digest = "verified-tools"

    def resolve(self, name, args):
        assert name == "gripper_set"
        return name, args


class Backend:
    controls = 0
    control_contract = "simulation-only"

    def __init__(self, config, tools, root):
        assert config["backend"] == "alphagym" and config["tools"] == "matched-arm"

    def reset(self, case):
        self.reset_digest = f"reset-{case['id']}"

    def observe(self):
        return {"observation": {"id": str(self.controls)}}

    def call(self, name, args, *, observation_id):
        assert observation_id == str(self.controls)
        self.controls += 1
        return {"status": "ok", "verification": {"verdict": "met"}}

    def score(self):
        return {"task_success": False}

    def close(self):
        pass


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(native_evaluation, "native_tools", lambda config: Tools())
    monkeypatch.setattr(native_evaluation, "NativeBackend", Backend)
    local = tmp_path / "rigo.local.json"
    local.write_text("{}")
    rigo = Rigo(local=local)
    rigo.registry.register_model("width", WidthModel())
    rigo.evaluation.registry.register(GripperCheck)
    return rigo


def test_registration_checks_protocol_version_and_signature(host):
    with pytest.raises(ContractError, match="dict"):
        host.registry.register_harness("v2", GripperCheck(), version="1")
    with pytest.raises(ContractError, match="HarnessSpec"):
        host.evaluation.registry.register(InspectCamera)

    class BadModel(WidthModel):
        def complete(self, messages):
            raise AssertionError

    with pytest.raises(ContractError, match="complete"):
        host.registry.register_model("bad", BadModel())

    class LegacyMismatch(InspectCamera):
        def describe(self):
            return {"version": "1.2"}

    with pytest.raises(ContractError, match="version"):
        host.registry.register_harness("custom", LegacyMismatch(), version="1.3")

    class LegacySignature(InspectCamera):
        def run_episode(self, episode, model, tools, *, artifact=None, settings=None, experience=None):
            raise AssertionError

    with pytest.raises(ContractError, match="experience"):
        host.registry.register_harness("custom", LegacySignature(), version="1.3")

    class V2Signature(InspectCamera):
        def describe(self):
            return HarnessSpec("v2", "1")

    with pytest.raises(ContractError, match="run_episode"):
        host.evaluation.registry.register(V2Signature)

    class WrongPreparation(GripperCheck):
        def prepare(self, development):
            raise AssertionError

    with pytest.raises(ContractError, match="prepare"):
        host.evaluation.registry.register(WrongPreparation)

    class Impostor(GripperCheck):
        def describe(self):
            return HarnessSpec("aspire", "1")

    with pytest.raises(ValueError, match="built-in"):
        host.evaluation.registry.register(Impostor)

    class Retired(GripperCheck):
        def describe(self):
            return HarnessSpec("agentic_libero", "2")

    with pytest.raises(ContractError, match="retired"):
        host.evaluation.registry.register(Retired)

    class Drifting(GripperCheck):
        version = "1"

        def describe(self):
            return HarnessSpec("demo", self.version)

    registry = HarnessRegistry()
    registry.register(Drifting)
    Drifting.version = "2"
    with pytest.raises(ContractError, match="changed"):
        registry.factory("demo")()


def test_native_roles_event_log_roundtrip_and_billing(host, tmp_path):
    assert "revision_limits" not in CONFIG.to_dict()
    prepared = host.evaluation.prepare(CONFIG, case_ids=[PREPARE])
    assert isinstance(prepared, PreparationResult)
    root = Path(prepared.output)
    assert root.parent == tmp_path / "outputs/evaluation"
    assert json.loads((root / "prepared.json").read_text()) == prepared.to_dict()
    assert prepared.provenance.scope == "target_task"
    assert prepared.trials[0].episode_role == "task_debugging"
    assert prepared.metrics.model_calls == 1
    report = host.evaluation.evaluate(CONFIG, prepared=root, case_ids=[SCORE])
    assert isinstance(report, ExperimentReport)
    assert report.contract == HARNESS_V2
    assert report.comparison == "revision_budget" and report.paired_count == 1
    assert report.revision_limits == [0, 2]
    first, second = report.episodes
    assert (first.revisions, second.revisions) == (0, 1)
    assert first.task_success is False and first.recoveries is None
    assert isinstance(first.trials[0], TrialResult)
    assert isinstance(second.revision_history[0], RevisionRecord)
    assert second.revision_history[0].trial_id == second.trials[0].id
    assert report.task_preparation.source_id == prepared.id
    assert host.evaluation.billing([report, report]).scoring_episodes == 2
    assert host.evaluation.billing([report, report]).preparation_sources == [prepared.id]
    root = Path(report.output)
    assert json.loads((root / "report.json").read_text()) == report.to_dict()
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert events[-1]["data"]["digest"] == report.digest
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert all(event["data"]["episode_role"] == "scoring" for event in events if event["type"] == "episode.started")
    with pytest.raises(FileExistsError):
        host.evaluation.evaluate(CONFIG, prepared=prepared, case_ids=[SCORE], output=report.output)
    data = report.to_dict()
    data["episodes"][0]["recoveries"] = [{"effect_id": "first", "program_digest": None}]
    recovery = ExperimentReport.from_dict(data).episodes[0].recoveries[0]
    assert isinstance(recovery, RecoveryRecord) and recovery.program_digest is None


def test_frozen_results_validate_digests_versions_and_reserved_cases(host):
    prepared = host.evaluation.prepare(CONFIG, case_ids=[PREPARE, SCORE])
    with pytest.raises(ValueError, match="disjoint"):
        host.evaluation.evaluate(CONFIG, prepared=prepared, case_ids=[SCORE])
    for field in ("metrics", "artifact", "provenance", "trials"):
        tampered = prepared.to_dict()
        tampered[field] = None
        with pytest.raises(ValueError, match="digest"):
            host.evaluation.evaluate(CONFIG, prepared=tampered, case_ids=[SCORE])
    model = host.registry.model("width")
    model.identity = {**model.identity, "revision": "2"}
    with pytest.raises(ValueError, match="binding digest"):
        host.evaluation.evaluate(CONFIG, prepared=prepared, case_ids=["relay-10001-left_to_right-nominal"])


def test_development_is_explicit_and_requires_a_different_task(host):
    prepared = host.evaluation.prepare(CONFIG, role="development", case_ids=[PREPARE])
    assert prepared.provenance.scope == "development"
    with pytest.raises(ValueError, match="different task"):
        host.evaluation.evaluate(CONFIG, prepared=prepared, case_ids=[SCORE])
    report = host.evaluation.evaluate(CONFIG, prepared=prepared, case_ids=[OTHER], revision_limits=[0])
    assert report.offline_preparation.source_id == prepared.id
    assert report.task_preparation is None and report.comparison == "single"


@pytest.mark.parametrize(
    "overrides",
    [
        {"contract": "rigo.harness/v1"},
        {"harness": "agentic_libero"},
        {"harness": "agentic_libero", "backend": "studio", "environment": "libero-pro", "task": "swap:0", "seeds": [1]},
        {"environment": "real.yam"},
        {"revision_limits": []},
        {"revision_limits": [True]},
        {"revision_limits": [0, 0]},
        {"revision_limits": [0, 1, 2]},
        {"settings": {"rsi": {"max_revisions_per_episode": 2}}},
        {"max_revisions_per_episode": 2},
        {"seeds": [10000]},
        {"backend": "real"},
        {"case_ids": []},
        {"model": {"api_key": "never-save"}},
    ],
)
def test_invalid_inputs_fail_before_dispatch(host, overrides):
    with pytest.raises(ValueError):
        host.evaluation.evaluate({**CONFIG.to_dict(), **overrides})
    assert not Path("outputs").exists()


def test_example_runs_without_a_real_model(host, tmp_path):
    result = paired(tmp_path / "paired", local=tmp_path / "rigo.local.json")
    assert result.paired_count == 1
    with pytest.raises(ValueError, match="Unknown"):
        Rigo().evaluation.evaluate(replace(CONFIG, case_ids=[SCORE]))
