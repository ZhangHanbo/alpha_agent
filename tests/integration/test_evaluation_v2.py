"""An external harness, using only the SDK, exercises the public v2 host."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "sdk"))
    from alpha_agent_sdk import harness

    return harness


class Backend:
    reset_digest = "identical"
    controls = 0
    control_contract = "fixture"

    def __init__(self, case):
        self.case = case
        self.success = False
        self.closed = False

    def reset(self, case):
        assert self.case == case
        self.reset_digest = f"scene-{case['seed']}"

    def observe(self):
        return {"observation": {"id": str(self.controls), "ground_truth": False, "seed": self.case["seed"]}}

    def call(self, name, args, *, observation_id):
        assert observation_id == str(self.controls)
        self.controls += 1
        failed = name == "pick" and self.controls == 1
        return {
            "receipt": {
                "status": "failed" if failed else "ok",
                "verification": {"verdict": "violated" if failed else "met"},
                "execution": {"evidence": {"task_success": False}},
            },
            **self.observe(),
        }

    def preflight(self, artifact):
        return ["invalid"] if "broken" in artifact["program"] else []

    def run_policy(self, artifact, *, on_start):
        if "decline" in artifact["program"]:
            return {"error": "sandbox not available"}
        on_start()
        self.controls += 2
        self.success = artifact["program"] == "win"
        return {"program_ok": True, "task_success": self.success, "tool_calls": 1}

    def score(self):
        return {"task_success": self.success}

    def close(self):
        self.closed = True


class Model:
    identity = {"name": "test"}

    def complete(self, messages, **kwargs):
        return SimpleNamespace(usage={"input_tokens": 10, "cost_usd": 0.1, "gpu_s": 1.0})


class Tools:
    digest = "fixture-tools"
    specs = []

    def resolve(self, tool, args):
        if tool != "open":
            raise ValueError("invalid tool")
        return tool, args


def run(sdk, method, *, artifacts=None, cases=None, limits=None, backend=Backend, emit=None, cancelled=None, **options):
    registry = sdk.HarnessRegistry()
    spec = registry.register(method)
    config = {"cases": cases or [{"seed": 1}], "revision_limits": limits or [0, 2], **options}
    result = registry.evaluate(
        spec.name,
        config,
        backend_factory=backend,
        model_factory=Model,
        tools=Tools(),
        artifact=artifacts,
        emit=emit,
        cancelled=cancelled,
    )
    json.dumps(result, allow_nan=False)
    return result


def test_revision_quota_on_launch_not_submission_and_reset_shares_resources(sdk):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1", supports_debugging=True)

        def run_episode(self, episode, model, tools, **kwargs):
            assert "ground_truth" not in episode.observe()["observation"]
            first = episode.run_policy({"program": "try"}, request_id="one")
            assert first["started"] and "task_success" not in first
            assert first == episode.run_policy({"program": "try"}, request_id="one")
            with pytest.raises(ValueError, match="Conflicting"):
                episode.run_policy({"program": "other"}, request_id="one")
            assert not episode.run_policy({"program": "try", "name": "renamed"}, mode="restart")["started"]
            if not episode.remaining_budget["revisions"]:
                assert not episode.run_policy({"program": "win"})["started"]
                return {}
            with episode.debugging():
                model.complete([])
                assert not episode.run_policy({"program": "broken"})["started"]
                assert not episode.run_policy({"program": "decline"})["started"]
            assert episode.remaining_budget["revisions"] == 2
            assert episode.run_policy({"program": "replacement"}, mode="restart")["started"]
            assert episode.remaining_budget["controls"] == 6
            assert episode.remaining_budget["calls"] == 62
            assert episode.run_policy({"program": "win"})["started"]
            assert not episode.run_policy({"program": "third"})["started"]
            assert episode.run_policy({"program": "win"})["started"]
            return {}

    events = []
    result = run(sdk, Harness, max_controls=10, emit=lambda kind, data: events.append((kind, data)))
    a, b = result["episodes"]
    assert result["status"] == "completed", result
    assert a["revisions"] == 0 and a["controls"] == 2 and a["task_success"] is False
    assert b["revisions"] == 2 and b["controls"] == 8 and b["task_success"] is True
    assert b["calls"] == 4 and len(b["trials"]) == 2
    assert b["trials"][1]["controls"] == 6
    assert b["revision_history"][0]["mode"] == "restart"
    assert b["online_s"] >= b["debug_s"] > 0
    assert a["recoveries"] is None and a["cost_usd"] == 0
    assert b["input_tokens"] == 10 and b["gpu_s"] == 1
    assert result["pairs"][0]["matched"] is True
    assert result["summary"][1]["cost_per_success_usd"] == 0.1
    assert sum(kind == "episode.completed" for kind, _ in events) == 2
    assert sum(kind == "trial.started" for kind, _ in events) == 3


def test_recovery_receipts_survive_observation_and_zero_revision_budget(sdk):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1", supports_recovery=True)

        def run_episode(self, episode, model, tools, **kwargs):
            reply = episode.call("pick", {}, observation_id="0", request_id="failed")
            assert "task_success" not in str(reply)
            with episode.recovery(cause="failed", goal="pick"):
                episode.call("look", {}, observation_id="1")
                if reply["observation"]["seed"] == 2:
                    episode.call("pick", {}, observation_id="2")
            return {}

    result = run(sdk, Harness, cases=[{"seed": 1}, {"seed": 2}], limits=[0])
    assert result["status"] == "completed"
    assert [r["recoveries"][0]["status"] for r in result["episodes"]] == ["inconclusive", "recovered"]
    assert all(r["revisions"] == 0 for r in result["episodes"])


def test_realized_resets_and_control_contracts_must_match(sdk):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1")

        def run_episode(self, episode, model, tools, **kwargs):
            return {}

    backend_ids = iter([1, 2])

    class Unpaired(Backend):
        def reset(self, case):
            idx = next(backend_ids)
            self.reset_digest = str(idx)
            self.control_contract = f"control-{idx}"

    pair = run(sdk, Harness, backend=Unpaired)["pairs"][0]
    assert not pair["matched"] and set(pair["reasons"]) == {"control_contract", "reset_digest"}


@pytest.mark.parametrize("continual", [False, True])
def test_private_snapshot_separation_and_alternating_order(sdk, continual):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1", supports_continual_learning=True)

        def run_episode(self, episode, model, tools, *, artifact, experience, settings):
            observed = dict(experience)
            experience["leak"] = "unexpected"
            return {"observed": observed, "experience_update": {"note": str(episode.remaining_budget["revisions"])}}

    result = run(sdk, Harness, cases=[{"seed": 1}, {"seed": 2}], continual=continual)
    assert [r["revision_limit"] for r in result["episodes"]] == [0, 2, 2, 0]
    expected = [{}, {}, {"note": "2"}, {"note": "0"}] if continual else [{}, {}, {}, {}]
    assert [r["outcome"]["observed"] for r in result["episodes"]] == expected
    assert bool(result["branches"]) == continual
    if continual:
        assert result["branches"]["2"][1]["diff"]["note"]
        assert len(result["branches"]["0"]) == 3


def test_rollback_and_sequence_after_online_action(sdk):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1", supports_debugging=True)

        def run_episode(self, episode, model, tools, **kwargs):
            episode.call("open", {}, observation_id="0")
            assert not episode.run_policy({"skill_program": [{"tool": "invalid", "args": {}}]})["started"]
            assert episode.run_policy({"skill_program": [{"tool": "open", "args": {}}]})["started"]
            assert episode.run_policy({"program": "old"})["started"]
            return {}

    row = run(sdk, Harness, limits=[2], artifacts={"program": "old"})["episodes"][0]
    assert row["status"] == "completed", row
    assert row["revisions"] == 2 and row["calls"] == 3


def test_cancellation_stops_schedule_and_keeps_first_receipt(sdk):
    events = []

    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1")

        def run_episode(self, episode, model, tools, **kwargs):
            episode.run_policy({"program": "test"})
            episode.run_policy({"program": "test"})
            return {}

    result = run(
        sdk, Harness, cancelled=lambda: "policy.completed" in events, emit=lambda name, event: events.append(name)
    )
    assert result["status"] == "cancelled" and len(result["episodes"]) == 1
    assert result["episodes"][0]["calls"] == 1
    assert not result["episodes"][0]["autonomous"]


def test_unknown_plugin_and_unavailable_usage_are_not_reported_as_zero(sdk):
    class Unknown(Model):
        def complete(self, messages, **kwargs):
            return {}

    class Plugin:
        def describe(self):
            return sdk.HarnessSpec("demo", "1", revisions_verifiable=False)

        def run_episode(self, episode, model, tools, **kwargs):
            model.complete([])
            episode.run_policy({"program": "win"})
            return {}

    result = sdk.HarnessRegistry()
    result.register(Plugin)
    report = result.evaluate(
        "demo",
        {"cases": [{"seed": 1}], "revision_limits": [0, 2]},
        backend_factory=Backend,
        model_factory=Unknown,
        tools=Tools(),
    )
    assert report["summary"][1]["cost_per_success_usd"] is None
    assert report["summary"][0]["revisions"] is None and not report["pairs"][0]["matched"]


def test_same_seed_rejected_before_dispatch(sdk):
    class Harness:
        def describe(self):
            return sdk.HarnessSpec("demo", "1")

        def run_episode(self, *args, **kwargs):
            raise AssertionError("Must reject the schedule before dispatch")

    with pytest.raises(ValueError, match="Duplicate case"):
        run(sdk, Harness, cases=[{"seed": 1}, {"seed": 1}])


@pytest.mark.parametrize("cost", [None, 1.4])
def test_task_search_cost_is_charged_once_per_group_without_inventing_revisions(sdk, cost):
    class Frozen:
        def describe(self):
            return sdk.HarnessSpec("aspire", "1")

        def run_episode(self, episode, model, tools, *, artifact, **kwargs):
            assert episode.run_policy(artifact)["started"]
            return {}

    prep = {
        "scope": "target_task",
        "artifact_id": "a",
        "metrics": {"elapsed_s": 120, "debug_s": 15, "cost_usd": cost, "trials": 5, "verifications": 1},
    }
    result = run(sdk, Frozen, cases=[{"seed": 1}, {"seed": 2}], artifacts={"program": "win"}, task_preparation=prep)
    assert result["task_preparation"] == prep
    for row in result["summary"]:
        assert row["preparation_status"] == "known" and row["task_preparation_s"] == 120
        assert row["revisions"] == 0 and row["episode_debug_s"] == 0
        assert row["debug_s"] == 7.5
        assert row["online_s"] == pytest.approx(row["episode_online_s"] + 60)
        assert row["cost_per_success_s"] == pytest.approx(row["episode_cost_per_success_s"] + 60)
        assert row["cost_per_success_usd"] == (cost / 2 if cost is not None else None)
        assert row["episode_cost_per_success_usd"] == 0


def test_unknown_preparation_never_looks_like_zero_overhead(sdk):
    class Frozen:
        def describe(self):
            return sdk.HarnessSpec("rax", "1")

        def run_episode(self, episode, model, tools, *, artifact, **kwargs):
            episode.run_policy(artifact)
            return {}

    artifact = {"program": "win"}
    prep = {"scope": "target_task", "artifact_id": "a", "metrics": None}
    row = run(sdk, Frozen, artifacts=artifact, task_preparation=prep)["summary"][0]
    assert row["preparation_status"] == "unknown" and row["episode_online_s"] > 0
    assert row["success_rate"] == 1 and row["revisions"] == 0
    assert all(row[key] is None for key in ("debug_s", "online_s", "cost_per_success_s", "cost_per_success_usd"))
    raw = run(sdk, Frozen, artifacts=artifact)["summary"][0]
    assert raw["preparation_status"] == "unknown" and raw["online_s"] is None

    class Generic(Frozen):
        def describe(self):
            return sdk.HarnessSpec("frozen", "1")

    baseline = run(sdk, Generic, artifacts=artifact)["summary"][0]
    assert baseline["preparation_status"] == "none"
    assert baseline["online_s"] == baseline["episode_online_s"] and baseline["debug_s"] == 0


@pytest.mark.parametrize("role", ["development", "task_debugging"])
def test_preparation_episodes_do_not_enter_scoring_denominator(sdk, role):
    class Method:
        def describe(self):
            return sdk.HarnessSpec("test", "1")

        def run_episode(self, episode, model, tools, **kwargs):
            episode.run_policy({"program": "win"})
            return {}

    events = []
    report = run(sdk, Method, episode_role=role, emit=lambda kind, data: events.append(data))
    assert all(event["episode_role"] == role for event in events)
    assert all(row["episode_role"] == role for row in report["episodes"])
    assert not report["pairs"]
    assert all(not row["episodes"] and row["success_rate"] is None for row in report["summary"])


def test_generic_read_does_not_prove_recovery_and_recovery_cannot_reset(sdk):
    class BackendRead(Backend):
        def call(self, name, args, *, observation_id):
            return super().call("pick", args, observation_id=observation_id)

    class Method:
        def describe(self):
            return sdk.HarnessSpec("test", "1", supports_recovery=True, supports_debugging=True)

        def run_episode(self, episode, model, tools, **kwargs):
            episode.call("focus_view", {}, observation_id="0", request_id="read")
            with episode.recovery(cause="read", goal="locate"):
                episode.call("focus_view", {}, observation_id="1")
                assert not episode.run_policy({"program": "edit"}, mode="restart")["started"]
            return {}

    rows = run(sdk, Method, backend=BackendRead, artifacts={"program": "original"})["episodes"]
    assert all(row["status"] == "completed" and row["revisions"] == 0 for row in rows)
    assert all(row["recoveries"][0]["status"] == "inconclusive" for row in rows)


def test_bad_experience_update_preserves_branch_and_next_case(sdk):
    class Method:
        def describe(self):
            return sdk.HarnessSpec("test", "1", supports_continual_learning=True)

        def run_episode(self, episode, model, tools, *, experience, **kwargs):
            if episode.observe()["observation"]["seed"] == 1:
                return {"experience_update": {"bad": float("nan")}}
            assert experience == {}
            return {"experience_update": {"ok": "second"}}

    report = run(sdk, Method, cases=[{"seed": 1}, {"seed": 2}], limits=[0], continual=True)
    initial, failed, new = report["branches"]["0"]
    assert failed["status"] == "failed" and failed["digest"] == initial["digest"]
    assert new["status"] == "updated" and new["entries"] == {"ok": "second"}


def test_failed_restart_keeps_prior_controls_and_original_reset_error(sdk):
    workers = []

    class FailOnRestart(Backend):
        def reset(self, case):
            workers.append(self)
            if len(workers) == 2:
                self.closed = True
                raise ValueError("original reset failed")
            super().reset(case)

        def score(self):
            raise AssertionError("Cannot score a failed reset")

        def close(self):
            if self.closed:
                raise RuntimeError("already closed")
            super().close()

    class Method:
        def describe(self):
            return sdk.HarnessSpec("test", "1", supports_debugging=True)

        def run_episode(self, episode, model, tools, **kwargs):
            episode.run_policy({"program": "first"})
            episode.run_policy({"program": "second"}, mode="restart")

    row = run(sdk, Method, backend=FailOnRestart, limits=[2])["episodes"][0]
    assert row["status"] == "failed" and row["error"] == "original reset failed"
    assert row["task_success"] is None and row["revisions"] == 0 and row["controls"] == 2
    assert row["trials"][1]["close_error"] == "already closed"
    assert all(worker.closed for worker in workers)
