"""Regression probes for the SDK 1.2 comparison and billing boundaries."""

from types import SimpleNamespace

import pytest

from alpha_agent_sdk import HarnessSpec, ModelIdentity
from alpha_agent.rigo.evaluation import run_development, run_experiment
from tests.integration.test_evaluation_v2 import Backend, Model, Tools
from tests.integration.test_v2_evaluation_adapters import ports

CASE = dict(environment="sim", suite="suite", task_id=42, init_mode="seeded")
SCORE = {"cases": [dict(CASE, seed=1)]}


def test_target_cost_once_per_comparison_and_once_on_actual_bill():
    prepared = run_development({"cases": [dict(CASE, seed=51)]}, **ports("cap", ["move(1)"]))
    assert prepared["provenance"]["scope"] == "target_task"
    result = run_experiment({**SCORE, "revision_limits": [0, 2]}, prepared=prepared, **ports("cap"))
    assert result["comparison"] == "repeatability"
    assert all(g["task_preparation_usd"] == 0.1 for g in result["summary"])
    assert result["billing"]["cost_usd"] == 0.1
    assert result["billing"]["preparation_sources"] == [prepared["provenance"]["source_id"]]
    assert result["paired_online_delta_s"] is None
    assert result["pairs"][0]["matched"]
    assert run_experiment(SCORE, prepared=prepared, **ports("cap"))["revision_limits"] == [0]


def test_offline_needs_disjoint_task_and_legacy_scope_cannot_bypass_cost():
    prepared = run_development(
        {"cases": [dict(CASE, seed=51)], "episode_role": "development"}, **ports("cap", ["move(1)"])
    )
    with pytest.raises(ValueError, match="different task"):
        run_experiment(SCORE, prepared=prepared, **ports("cap"))
    with pytest.raises(ValueError, match="target_task"):
        run_experiment({**SCORE, "task_preparation": {"scope": "development"}}, **ports("cap"))


def test_accounting_keeps_missing_cost_unknown_for_imported_sym_ex():
    report = run_experiment(SCORE, artifact={"program": "move(1)", "sym_ex": {"verdict": "APPROVE"}}, **ports("sym-ex"))
    assert report["billing"]["cost_usd"] is None
    assert report["summary"][0]["preparation_status"] == "unknown"


class Method:
    def describe(self):
        return HarnessSpec(
            "demo", "1", supports_recovery=True, supports_debugging=True, supports_continual_learning=True
        )

    def run_episode(self, episode, model, tools, **kwargs):
        return {"experience_update": {"note": str(episode.remaining_budget["revisions"])}}


def run(method=Method, models=Model, **config):
    return run_experiment(
        {**SCORE, **config}, harness_factory=method, backend_factory=Backend, model_factory=models, tools=Tools()
    )


@pytest.mark.parametrize(
    "identities,expected",
    [
        ([ModelIdentity(model="a"), ModelIdentity(model="b")], False),
        ([ModelIdentity(model="a", backend={"x": 1}), {"model": "a", "backend": {"x": 1}}], True),
        ([{}, {}], False),
    ],
)
def test_sdk_model_identity_required_for_pairs(identities, expected):
    values = iter(identities)
    report = run(models=lambda: SimpleNamespace(identity=next(values)))
    assert report["pairs"][0]["matched"] is expected
    if not expected:
        assert "model_digest" in report["pairs"][0]["reasons"]


def test_private_branches_remain_visible_but_require_same_episode_experience_to_pair():
    report = run(cases=[{"seed": 1}, {"seed": 2}], continual=True)
    assert report["paired_count"] == 1
    assert report["pairs"][1]["reasons"] == ["experience_digest"]
    assert all(g["episodes"] == 2 for g in report["summary"])


def test_replaced_program_invalidates_recovery_cause_even_on_same_scene():
    class Replace(Method):
        def run_episode(self, episode, model, tools, **kwargs):
            episode.call("pick", {}, request_id="failed", observation_id="0")
            assert episode.run_policy({"program": "updated"})["started"]
            with pytest.raises(ValueError, match="outstanding"):
                with episode.recovery(cause="failed", goal="pick"):
                    pass
            episode.call("pick", {}, observation_id="3")
            return {}

    row = run(Replace, revision_limits=[2])["episodes"][0]
    assert row["status"] == "completed", row
    assert row["revisions"] == 1 and not row["recoveries"]


def test_terminal_reason_and_legacy_quota_are_not_silently_overwritten():
    class Limited(Method):
        def run_episode(self, episode, model, tools, **kwargs):
            episode.finish()
            return {"stop_reason": "decision_budget_exhausted"}

    report = run(Limited)
    assert report["episodes"][0]["termination_reason"] == "decision_budget_exhausted"
    with pytest.raises(ValueError, match="revision_limits"):
        run(Limited, settings={"rsi": {"max_revisions_per_episode": 0}})


def test_online_rax_uses_only_the_scoring_loop():
    report = run_experiment(SCORE, **ports("rax-online", [("move", {}), ("finish", {})]))
    (row,) = report["episodes"]
    assert row["status"] == "completed" and row["calls"] == 1
    assert row["model_calls"] == 2 and row["artifact_digest"] is None
    assert report["task_preparation"] is None


@pytest.mark.parametrize("change", ["reset_digests", "episode_ids", "trials"])
def test_preparation_evidence_cannot_be_lost_on_import(change):
    prepared = run_development({"cases": [dict(CASE, seed=51)]}, **ports("cap", ["move(1)"]))
    if change == "trials":
        prepared["trials"].clear()
    else:
        prepared["provenance"][change].clear()
    with pytest.raises(ValueError, match="evidence"):
        run_experiment(SCORE, prepared=prepared, **ports("cap"))


@pytest.mark.parametrize("explicit", [True, False])
def test_one_failure_chain_can_only_be_resolved_once(explicit):
    from contextlib import nullcontext

    class Retry(Method):
        def run_episode(self, episode, *args, **kwargs):
            episode.call("pick", {}, request_id="root", observation_id="0")
            with episode.recovery(cause="root", goal="pick") if explicit else nullcontext():
                episode.call("pick", {}, request_id="second", observation_id="1")
            for index in (2, 3):
                episode.call("pick", {}, observation_id=str(index))
            return {}

    class RetryBackend(Backend):
        def call(self, *args, **kwargs):
            result = super().call(*args, **kwargs)
            if self.controls == 2:
                result["receipt"]["verification"]["verdict"] = "violated" if explicit else "inconclusive"
            return result

    row = run_experiment(
        {**SCORE, "revision_limits": [0]},
        harness_factory=Retry,
        model_factory=Model,
        tools=Tools(),
        backend_factory=RetryBackend,
    )["episodes"][0]
    assert row["status"] == "completed"
    assert [r["status"] for r in row["recoveries"]] == ["failed" if explicit else "inconclusive", "recovered"]


def test_only_agent_execution_can_exhaust_the_deadline(monkeypatch):
    from alpha_agent.rigo.evaluation import episode

    clock = [10]
    monkeypatch.setattr(episode, "monotonic", lambda: clock[0])

    class Delayed(Backend):
        def close(self):
            clock[0] += 10

    result = run_experiment(
        {**SCORE, "max_wall_s": 5}, harness_factory=Method, tools=Tools(), model_factory=Model, backend_factory=Delayed
    )
    assert result["paired_count"] == 1
    assert all(row["finalize_s"] == 10 for row in result["episodes"])


def test_duplicate_case_labels_protocol_and_billing_conflicts():
    from alpha_agent.rigo.evaluation.reports import billing_for, report_for

    with pytest.raises(ValueError, match="Duplicate case"):
        run(cases=[dict(CASE, seed=1, partition=label) for label in ("a", "b")])
    left = run(protocol="native", revision_limits=[0])
    right = run(protocol="research", revision_limits=[2])
    assert not report_for(left["episodes"] + right["episodes"], [0, 2])["paired_count"]
    row = left["episodes"][0]
    with pytest.raises(ValueError, match="Conflicting"):
        billing_for([left, {"episodes": [{**row, "cost_usd": 5}]}])


def test_declined_restart_cannot_give_a_free_reset():
    class Restart(Method):
        def run_episode(self, episode, *args, **kwargs):
            episode.call("pick", {}, observation_id="0")
            episode.run_policy({"program": "decline"}, mode="restart")
            episode.run_policy({"program": "win"})
            return {}

    (row,) = run(Restart, revision_limits=[1])["episodes"]
    assert row["status"] == "failed" and row["revisions"] == 0
    assert row["calls"] == 1 and not row["trials"][1]["programs"]


def test_frozen_preflight_rejection_does_not_award_an_initially_true_goal():
    class Satisfied(Backend):
        def score(self):
            return {"task_success": True}

    report = run_experiment(
        SCORE,
        artifact={"program": "broken", "sym_ex": {"verdict": "APPROVE"}},
        **{**ports("sym-ex"), "backend_factory": Satisfied},
    )
    (row,) = report["episodes"]
    assert row["status"] == "failed" and row["task_success"] is True
    assert report["summary"][0]["successes"] == 0
