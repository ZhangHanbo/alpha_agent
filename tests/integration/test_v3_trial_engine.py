"""The same simulated task exercised through the shared v3 runtime."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.evaluation.v3.engine import run_experiment


class Backend:
    control_contract = "panda"
    evidence_complete = True

    def __init__(self, case):
        self.controls = 0
        self.success = False
        self.finished = False

    def reset(self, case):
        self.reset_digest = case.get("scene", f"reset-{case['seed']}")
        self.seed = case["seed"]

    def observe(self):
        return {"observation": {"id": str(self.controls), "seed": self.seed, "ground_truth": self.success}}

    def call(self, name, args, *, observation_id):
        assert observation_id == str(self.controls)
        self.controls += 1
        self.success = name in {"regrasp", "win"}
        failed = name == "drop"
        return {
            "receipt": {
                "status": "failed" if failed else "ok",
                "verification": {
                    "verdict": "met" if self.success else "inconclusive",
                    "effect_id": "held",
                    "required": name == "verify",
                },
            }
        }

    def preflight(self, artifact):
        return []

    def run_policy(self, artifact, *, on_start):
        on_start()
        self.controls += 1
        self.success = artifact["program"] == "win"
        return {"program_ok": True, "task_success": self.success}

    def score(self):
        return {"task_success": self.success}

    def close(self):
        return {"videos": [{"camera": "wrist", "url": "video.mp4"}]}


class Model:
    identity = {"model": "fixture"}

    def complete(self, messages):
        return SimpleNamespace(usage={"input_tokens": 10, "cost_usd": 0.25})


class Tools:
    specs = []
    digest = "tools"

    def resolve(self, name, args):
        return name, args


class Method:
    def describe(self):
        return dict(
            name="fixture",
            version="1",
            supports_debugging=True,
            supports_recovery=True,
            supports_continual_learning=True,
        )

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        assert "ground_truth" not in trial.observe()["observation"]
        trial.run_policy({"program": "win" if trial.observe()["observation"]["seed"] != 5 else "miss"})
        return {}


def plan(budget=0, count=1, *, budgets=None, ntasks=1, limits=None, **options):
    tasks = [
        dict(
            id=f"t{t}",
            environment="fixture",
            task=str(t),
            debug_cases=[{"seed": 51}, {"seed": 52}, {"seed": 53}],
            test_cases=[{"seed": k + 1} for k in range(count)],
        )
        for t in range(ntasks)
    ]
    return dict(
        id="fixture",
        contract="rigo.harness/v3",
        tasks=tasks,
        harness=dict(name="fixture", version="1", settings={}),
        limits={"max_wall_s": 900, "max_calls": 64, "max_controls": 1000, **(limits or {})},
        evaluation=dict(max_debug_trials=budget, num_test_trials=count, budgets=budgets, **options),
    )


def run(factory, config, *, emit=None, cancelled=None, **kwargs):
    def bindings(task):
        return (
            dict(
                backend_factory=Backend,
                model_factory=Model,
                tools=Tools(),
                harness_factory=factory,
                experience={},
                artifact=None,
                history=[],
                settings={},
            )
            | kwargs
        )

    report = run_experiment(config, bindings=bindings, emit=emit, cancelled=cancelled)
    json.dumps(report, allow_nan=False)
    return report


def test_budget_charges_every_reset_and_records_every_score_before_next_trial():
    class Repeat(Method):
        def debug_task(self, task, model, tools, **kwargs):
            for k in range(3):

                def execute(trial, n=k):
                    model.complete([])
                    trial.run_policy({"program": "win" if n == 2 else "miss"})
                    return {}

                mode = "next" if k == 0 else "repeat"
                result = task.run_debug_trial(execute, initialization=mode, request_id=str(k))
                assert result == task.run_debug_trial(execute, initialization=mode, request_id=str(k))
            assert task.remaining == 0
            with pytest.raises(ValueError, match="budget"):
                task.run_debug_trial(execute)
            model.complete([])  # between trials
            return {"program": "win"}

    events = []
    report = run(Repeat, plan(3, 5), emit=lambda k, v: events.append((k, v)))
    assert report["status"] == "completed", report
    summary = report["summary"]
    assert summary["overall_sr"] == 5 / 8 and summary["test_sr"] == 4 / 5
    assert summary["debug_trials"] == 3 and summary["test_trials"] == 5
    assert summary["total_online_usd"] == 1
    trials = report["tasks"][0]["trials"]
    assert [x["task_success"] for x in trials[:3]] == [False, False, True]
    assert [x["seed"] for x in trials[:3]] == [51, 51, 51]
    assert [k for k, v in events if k in ("trial.started", "trial.completed")] == [
        "trial.started",
        "trial.completed",
    ] * 8
    assert all(t["videos"] and "episode_id" not in t for t in trials)
    assert len({t["id"] for t in trials}) == 8


def test_zero_debug_trials_allows_changes_recovery_and_no_hidden_restart():
    class Repair(Method):
        def debug_task(self, *args, **kwargs):
            pytest.fail("zero extra trials")

        def run_trial(self, trial, *args, **kwargs):
            assert "revisions" not in trial.remaining_budget
            with pytest.raises(TypeError):
                trial.run_policy({"program": "try"}, mode="restart")
            trial.run_policy({"program": "initial"})
            trial.call("drop", {}, observation_id="1", request_id="failure")
            with trial.recovery(cause="failure", goal="hold"):
                for n in range(10):
                    assert trial.run_policy({"program": str(n)})["started"]
                trial.call("regrasp", {}, observation_id="12")
            return {}

    result = run(Repair, plan())
    row = result["tasks"][0]["trials"][0]
    assert result["summary"]["total_trials"] == 1
    assert row["revisions"] == 10 and row["quality"] == "recovered_success"
    assert row["recoveries"][0]["status"] == "recovered"


def test_skill_steps_follow_declared_effect_contract():
    class Skill(Method):
        def run_trial(self, trial, *args, **kwargs):
            def skill(action):
                return {"skill_program": [{"tool": action, "args": {}}, {"tool": "win", "args": {}}]}

            assert not trial.run_policy(skill("verify"))["program_ok"]
            assert trial.run_policy(skill("open"))["program_ok"]
            return {}

    row = run(Skill, plan())["tasks"][0]["trials"][0]
    assert row["task_success"] is True and row["calls"] == 3


pytest_plugins = ["tests.integration.test_plugin_driver"]


def test_plugin_same_score_and_no_restart_capability(example_worker):
    from alpha_agent.rigo.evaluation.plugins import IsolatedHarnessV3
    from alpha_agent.rigo.evaluation.v3.config import plan_experiment

    local, _, package = example_worker("harness")

    class Camera(Backend):
        def observe(self):
            return {**super().observe(), "embodiment": {"cameras": ["wrist"]}}

        def call(self, name, args, *, observation_id):
            assert name == "focus_view" and args == {"camera": "wrist"}
            return super().call("win", args, observation_id=observation_id)

    def factory():
        return IsolatedHarnessV3(package.spec.id, backend="alphagym", seed=1, local=local, digest=package.digest)

    plan = plan_experiment(
        {
            "harness": {"name": package.spec.id},
            "tasks": [{"task": "wrist", "environment": "alphagym"}],
            "evaluation": {"num_test_trials": 1},
        },
        factories={package.spec.id: factory},
    )
    assert "mode" not in factory()._program_spec({"focus_view"})["parameters"]["properties"]
    result = run(factory, plan, backend_factory=Camera, tools=SimpleNamespace(specs=[{"name": "focus_view"}]))
    trial = result["tasks"][0]["trials"][0]
    assert trial["status"] == "completed", trial.get("error")
    assert trial["calls"] == 1 and trial["outcome"]["extension"]["digest"] == package.digest
    assert result["summary"]["overall_sr"] == 1


def test_active_failure_corrected_by_a_new_program_requires_goal_evidence():
    class Inner(Backend):
        def run_policy(self, artifact, **kwargs):
            response = super().run_policy(artifact, **kwargs)
            event = {"name": "pregrasp", "status": "ok", "effect_id": "approach", "step": self.controls}
            if not self.success:
                event.update(name="grasp", effect_id="grasp", status="failed")
            return {**response, "tool_events": [event], "tool_calls": 1}

    class Repair(Method):
        def run_trial(self, trial, model, *args, **kwargs):
            trial.run_policy({"program": "miss"}, request_id="original")
            with trial.recovery(cause="original:0", goal="grasp"):
                model.complete([])
                trial.run_policy({"program": "win"})
            return {}

    record = run(Repair, plan(), backend_factory=Inner)["tasks"][0]["trials"][0]
    assert record["task_success"] and record["quality"] == "recovered_success"
    assert record["severity"] == "recoverable"
    assert record["recovery_attempts"] == record["recovery_steps"] == 1
    assert record["recovery_cost_usd"] == 0.25 and 0 < record["recovery_s"] <= record["online_s"]
    assert record["recoveries"][0]["status"] == "inconclusive"


def test_failure_severity_depends_on_native_irreversibility():
    class Irreversible(Backend):
        def score(self):
            return {"task_success": False, "irreversible": True}

    result = run(Method, plan(), backend_factory=Irreversible)
    assert result["tasks"][0]["trials"][0]["severity"] == "critical"
    assert result["summary"]["critical_failure_rate"] == 1

    class Abandon(Method):
        def run_trial(self, trial, *args, **kwargs):
            trial.call("drop", {}, observation_id="0")
            return {"stop_reason": "gave_up"}

    record = run(Abandon, plan())["tasks"][0]["trials"][0]
    assert record["quality"] == "failed" and record["severity"] == "unknown"


def test_transparent_and_opaque_execution_have_distinct_quality():
    class Opaque(Backend):
        evidence_complete = False

    unknown = run(Method, plan(), backend_factory=Opaque)
    assert unknown["tasks"][0]["trials"][0]["quality"] == "success_unknown_quality"
    assert not unknown["summary"]["quality_rankable"]
    visible = run(Method, plan())
    assert visible["tasks"][0]["trials"][0]["quality"] == "clean_success"
    assert visible["summary"]["quality_rankable"]


def test_alias_layout_rejected_before_ill_gotten_second_observation_or_score():
    observed = []
    scored = []

    class Leaky(Backend):
        def observe(self):
            observed.append(self.seed)
            return super().observe()

        def score(self):
            scored.append(self.seed)
            return super().score()

    config = plan(0, 2)
    config["tasks"][0]["test_cases"][1]["scene"] = "reset-1"
    result = run(Method, config, backend_factory=Leaky)
    assert result["status"] == "incomplete"
    assert observed == [1, 1] and scored == [1]
    assert result["summary"]["total_trials"] == 2 and result["summary"]["overall_sr"] is None
    assert result["summary"]["score_coverage"] == 0.5
    assert "distinct" in result["tasks"][0]["trials"][1]["reset_error"]


class Search(Method):
    def describe(self):
        return {**super().describe(), "requires_artifact": True}

    def debug_task(self, task, model, tools, *, experience, settings):
        def step(trial):
            trial.run_policy({"program": "miss"})
            return {"experience_update": {"debug": experience.get("debug", 0) + 1}}

        task.run_debug_trial(step)
        return {"program": "win"}


def test_no_delivery_keeps_actual_debug_failures_and_unsampled_test_denominator():
    class Failed(Search):
        def debug_task(self, *args, **kwargs):
            super().debug_task(*args, **kwargs)
            return None

    result = run(Failed, plan(1, 5))
    task = result["tasks"][0]
    assert result["status"] == "incomplete" and task["status"] == "not_delivered"
    assert len(task["trials"]) == 1 and task["trials"][0]["task_success"] is False
    assert result["summary"]["total_online_s"] > 0 and result["summary"]["test_sr"] is None
    assert result["summary"]["cost_per_success_s"] is None and result["summary"]["end_to_end_sr"] == 0
    assert not result["summary"]["rankable"]


def test_history_deduplicates_and_unknown_history_never_masquerades_as_direct():
    saved = []

    def save_artifact(artifact, debug):
        saved.append((artifact, debug))
        return "saved"

    run(Search, plan(1), save_artifact=save_artifact)
    artifact, history = saved[0]
    result = run(Search, plan(1), artifact=artifact, history=history + deepcopy(history))
    task = result["tasks"][0]
    assert task["summary"]["debug_trials"] == 1 and task["summary"]["overall_sr"] == 0.5
    assert task["summary"]["rankable"] and task["deployment"]["debug_trials"] == 0
    assert task["summary"]["total_online_s"] > task["deployment"]["total_online_s"]
    over = run(Search, plan(), artifact=artifact, history=history)["tasks"][0]
    assert over["history_status"] == "over_budget" and not over["summary"]["rankable"]
    assert over["deployment"]["overall_sr"] == 1
    unknown = run(Search, plan(), artifact=artifact, history=None)["tasks"][0]
    assert unknown["summary"]["overall_sr"] is None and unknown["summary"]["total_online_s"] is None
    assert unknown["deployment"]["overall_sr"] == 1


def test_independent_test_feedback_private_snapshot_and_separate_budget_branches():
    seen = []

    class Branch(Search):
        def run_trial(self, trial, model, tools, *, artifact, experience, settings):
            seen.append(deepcopy(experience))
            assert artifact["program"] == "win"
            artifact["program"] = "poison"
            experience["poison"] = True
            trial.run_policy({"program": "win"})
            return {"experience_update": {"hidden": True}}

    result = run(Branch, plan(2, 2, budgets=[1, 2], ntasks=2, continual=True))
    assert result["status"] == "completed"
    assert seen == [{}] * 4 + [{"debug": 1}] * 4
    assert result["summary"] == {}
    assert [t["budget"] for t in result["tasks"]] == [1, 2, 2, 1]
    assert [g["summary"]["pooled"]["total_trials"] for g in result["groups"]] == [6, 6]
    assert all(p["matched"] for p in result["pairs"]) and len(result["pairs"]) == 4
    for values in result["branches"].values():
        assert len(values) == 3
        assert values[-1]["entries"] == {"debug": 2} and "trial_id" in values[-1]


def test_paired_comparison_requires_matching_realization_control_and_tools():
    class Mismatch(Backend):
        index = 0

        def reset(self, case):
            Mismatch.index += 1
            super().reset(case)
            self.control_contract = str(Mismatch.index)
            self.reset_digest += str(Mismatch.index)

    result = run(Method, plan(budgets=[0, 1]), backend_factory=Mismatch)
    pair = result["pairs"][0]
    assert not pair["matched"] and set(pair["reasons"]) == {"control_contract", "reset_digest"}


def test_stopped_trial_finalized_and_never_retried():
    stopped = []

    def emit(kind, data):
        if kind == "policy.started":
            stopped.append(data["trial_id"])

    result = run(Method, plan(0, 5), cancelled=lambda: bool(stopped), emit=emit)
    task = result["tasks"][0]
    assert result["status"] == task["status"] == "cancelled"
    assert len(task["trials"]) == 1
    trial = task["trials"][0]
    assert trial["videos"] and trial["quality"] == "interrupted" and not trial["autonomous"]
    assert not result["summary"]["rankable"] and not result["summary"]["successes"]


def test_task_caps_survive_inter_trial_compilation_and_model_reconnect():
    class Compiling(Search):
        def debug_task(self, task, model, tools, **kwargs):
            model.complete([])
            return super().debug_task(task, model, tools, **kwargs)

        def run_trial(self, trial, model, *args, **kwargs):
            model.complete([])
            return super().run_trial(trial, model, *args, **kwargs)

    result = run(Compiling, plan(1, 5, limits={"max_task_model_calls": 2}))
    assert result["status"] == "incomplete"
    assert result["tasks"][0]["error"] == "task_model_calls_budget"
    assert result["summary"]["model_calls"] == 2 and result["summary"]["total_online_usd"] == 0.5
    second = run(Method, plan(0, 5, limits={"max_task_controls": 2}))
    assert second["tasks"][0]["error"] == "task_controls_budget" and second["summary"]["test_trials"] == 2


@pytest.mark.parametrize("name", ["aspire", "rax"])
def test_search_and_controller_compilation_are_scored_debug_trials(name):
    from alpha_agent.rigo.evaluation.v3.adapters import builtin_factories
    from alpha_agent.rigo.evaluation.v3.config import plan_experiment
    from tests.integration.test_v2_evaluation_adapters import ports

    factories = builtin_factories()
    options = {"profile": "budget_matched", "budgets": [0, 2, 6], "num_test_trials": 2}
    config = plan_experiment(
        {"harness": {"name": name}, "tasks": [{"task": "target", "environment": "alphagym"}], "evaluation": options},
        factories=factories,
    )

    def bindings(task):
        replies = ["move(1)"] if name == "aspire" else [("move", {}), ("finish", {}), "def main(): move(1)\nmain()"]
        return {**ports(name, replies), "harness_factory": factories[name]}

    result = run_experiment(config, bindings=bindings)
    direct, two, six = result["tasks"]
    assert direct["status"] == "not_delivered" and direct["trials"] == []
    assert two["status"] == six["status"] == "completed", two.get("error")
    assert [t["seed"] for t in two["trials"]] == [51, 52, 1, 2]
    assert [t["role"] for t in two["trials"]] == ["debug", "debug", "test", "test"]
    assert [t["verification"] for t in two["trials"]] == [False, True, False, False]
    assert all(t["model_calls"] == 0 for t in two["trials"][2:])
    assert two["summary"]["test_sr"] == 1
    assert two["summary"]["overall_sr"] == (1 if name == "aspire" else 0.75)
    assert two["summary"]["model_calls"] == (1 if name == "aspire" else 3)
    assert two["summary"]["total_online_usd"] == pytest.approx(0.1 if name == "aspire" else 0.3)


def test_frozen_controller_executes_without_model_and_keeps_both_scores():
    from alpha_agent.rigo.evaluation.v3.adapters import builtin_factories

    result = run(builtin_factories()["aspire"], plan(6, 1), model_factory=lambda: None, artifact={"program": "win"})
    row = result["tasks"][0]["trials"][0]
    assert row["program_ok"] and row["task_success"] and row["model_calls"] == 0
    assert row["model_digest"] and result["summary"]["debug_trials"] == 0


def test_explicit_sequential_protocol_commits_test_feedback_only_between_tasks():
    seen = []

    class Sequential(Method):
        def run_trial(self, *args, experience, **kwargs):
            seen.append(deepcopy(experience))
            return {"experience_update": {"v": len(seen)}}

    result = run(Sequential, plan(0, 2, ntasks=2, continual=True, sequential=True))
    assert result["status"] == "completed"
    assert seen == [{}, {}, {"v": 2}, {"v": 2}]
    assert all(revision["role"] == "test" for revision in result["branches"]["0"][1:])
    assert result["sequential"] and result["branches"]["0"][-1]["entries"]["v"] == 4


def test_manual_or_unsupported_execution_never_gets_unearned_credit():
    class Manual(Backend):
        def score(self):
            return {"task_success": True, "autonomous": False}

    result = run(Method, plan(), backend_factory=Manual)
    row = result["tasks"][0]["trials"][0]
    assert row["task_success"] and not row["autonomous"]
    assert row["quality"] == "interrupted" and not result["summary"]["rankable"]

    class NoRecovery(Method):
        def describe(self):
            return {**super().describe(), "supports_recovery": False}

    result = run(NoRecovery, plan())
    row = result["tasks"][0]["trials"][0]
    assert row["task_success"] and row["recovery_attempts"] is None and row["recovery_steps"] is None
    assert result["summary"]["recovery_s"] is None


def test_success_after_unlinked_failure_never_fabricates_recovery():
    class FinalFailure(Backend):
        def call(self, name, args, **kwargs):
            data = super().call(name, args, **kwargs)
            # The goal remained met after an unrelated failed auxiliary operation.
            self.success = True
            return data

    class Op(Method):
        def run_trial(self, trial, *args, **kwargs):
            trial.call("drop", {}, observation_id="0")
            return {}

    result = run(Op, plan(), backend_factory=FinalFailure)
    row = result["tasks"][0]["trials"][0]
    assert row["task_success"] and row["quality"] == "success_unknown_quality"
    assert row["recovery_attempts"] == 0 and result["summary"]["overall_sr"] == 1


def test_inferred_recovery_can_match_distinct_tools_by_effect_but_never_by_name_alone():
    class Repair(Method):
        def run_trial(self, trial, *args, **kwargs):
            trial.call("drop", {}, observation_id="0")
            trial.run_policy({"program": "new"})
            trial.call("win", {}, observation_id="2")
            return {}

    result = run(Repair, plan())
    row = result["tasks"][0]["trials"][0]
    assert row["quality"] == "recovered_success"
    recovery = row["recoveries"][0]
    assert recovery["status"] == "recovered" and recovery["source"] == "inferred"
    assert recovery["cause"] == row["failures"][0]["id"]
    assert row["recovery_steps"] == 1 and row["recovery_s"] > 0


def test_unknown_program_step_offsets_and_times_are_not_fabricated():
    class Partial(Backend):
        def run_policy(self, artifact, **kwargs):
            body = super().run_policy(artifact, **kwargs)
            drop = {"name": "grasp", "status": "failed", "step": None, "effect_id": "held"}
            repair = {"name": "close", "status": "ok", "effect_id": "held", "verification": "met"}
            return {**body, "tool_calls": 2, "tool_events": [drop, repair]}

    result = run(Method, plan(), backend_factory=Partial)
    row = result["tasks"][0]["trials"][0]
    assert row["task_success"] and row["recovery_attempts"] == 1
    assert row["recovery_s"] is None and row["recovery_steps"] is None


def test_debug_harness_can_explicitly_adopt_local_successful_experience_without_held_out_leak():
    class Learn(Method):
        def debug_task(self, task, model, tools, *, experience, settings):
            def debug(trial):
                trial.run_policy({"program": "win"})
                return {"experience_update": {"skill": "use handle"}}

            row = task.run_debug_trial(debug)
            assert task.apply_experience(row["trial_id"]) == {"skill": "use handle"}
            assert task.apply_experience(row["trial_id"]) == {"skill": "use handle"}
            with pytest.raises(ValueError):
                task.apply_experience("foreign")
            return None

        def run_trial(self, trial, *args, experience, **kwargs):
            trial.run_policy({"program": "win" if experience else "miss"})
            return {"experience_update": {"skill": "invalid test feedback"}}

    result = run(Learn, plan(1, 2, budgets=[0, 1], ntasks=2))
    assert result["status"] == "completed", result["tasks"][1].get("error")
    assert result["groups"][1]["summary"]["test_sr"] == 1
    assert result["groups"][0]["summary"]["test_sr"] == 0
    assert not result["branches"]
    assert all(pair["matched"] for pair in result["pairs"])
    record = result["tasks"][1]
    assert len(record["experience_updates"]) == 1
    assert record["experience_updates"][0]["trial_id"] == record["trials"][0]["id"]
    assert record["trials"][1]["experience_digest"] != record["experience_digest"]


def test_cannot_adopt_failed_or_unverified_experience():
    class Reject(Method):
        def debug_task(self, task, model, tools, **kwargs):
            row = task.run_debug_trial(lambda trial: {"experience_update": {"wrong": "skill"}})
            with pytest.raises(ValueError):
                task.apply_experience(row["trial_id"])

        def run_trial(self, *args, experience, **kwargs):
            assert experience == {}
            return {}

    result = run(Reject, plan(1))
    assert result["status"] == "completed"


def test_missing_history_allows_deployment_and_reports_unknown_cost():
    result = run(Search, plan(), artifact={"program": "win"}, history=[{"id": "cached", "role": "debug"}])
    task = result["tasks"][0]
    assert task["history_status"] == "unknown" and not task["summary"]["rankable"]
    assert task["trials"][0]["historical"] and task["deployment"]["test_sr"] == 1
    assert task["summary"]["debug_trials"] is None and task["summary"]["online_s"] is None


def test_incomplete_quality_and_unknown_severity_are_never_zero_rates():
    class Opaque(Backend):
        evidence_complete = False

    unknown = run(Method, plan(), backend_factory=Opaque)["summary"]
    assert unknown["quality_coverage"] == unknown["severity_coverage"] == 0
    for key in ["critical_failure_rate", "clean_success_rate", "recovered_success_rate", "recovery_attempts"]:
        assert unknown[key] is None
    clean = run(Method, plan())["summary"]
    assert clean["quality_coverage"] == clean["severity_coverage"] == 1
    assert clean["critical_failure_rate"] == 0 and clean["clean_success_rate"] == 1


def test_cancel_while_factory_preparing_never_initializes_or_scores_a_fake_trial():
    stopped = []

    class NotOpened(Backend):
        def __init__(self, case):
            super().__init__(case)
            stopped.append(True)

        def reset(self, case):
            pytest.fail("No initialization permitted after cancellation")

    result = run(Method, plan(), backend_factory=NotOpened, cancelled=lambda: bool(stopped))
    assert result["status"] == "cancelled"
    assert not result["tasks"][0]["trials"]


def test_ineligible_cached_budget_cannot_form_a_matched_pair():
    prior = run(Search, plan(1))["tasks"][0]["trials"][:1]
    result = run(Search, plan(1, budgets=[0, 1]), artifact={"program": "win"}, history=prior)
    pair = result["pairs"][0]
    assert not pair["matched"] and "ineligible_history" in pair["reasons"]
    assert all(task["deployment"]["rankable"] for task in result["tasks"])


def test_later_binding_failure_keeps_previous_scores_and_marks_coverage():
    config = plan(ntasks=2)

    def bind(task):
        if task["task"] == "1":
            raise RuntimeError("Provider disconnected")
        return dict(backend_factory=Backend, harness_factory=Method, tools=Tools(), model_factory=Model)

    report = run_experiment(config, bindings=bind)
    first, second = report["tasks"]
    assert first["trials"][0]["task_success"] and first["summary"]["overall_sr"] == 1
    assert second["status"] == "not_delivered" and not second["trials"]
    assert report["status"] == "incomplete" and not report["summary"]["rankable"]
    assert report["summary"]["end_to_end_sr"] == 0.5
    assert report["summary"]["pooled"]["test_trials"] == 1


def test_learning_series_tracks_reuse_only_when_supported_by_evidence():
    class Learner(Method):
        def debug_task(self, task, model, tools, *, experience, settings):
            def step(trial):
                trial.run_policy({"program": "win"})
                return {"experience_update": {"skill": "working"}, "experience_used": list(experience)}

            task.run_debug_trial(step)

    report = run(Learner, plan(1, ntasks=2, continual=True))
    first, second = report["groups"][0]["learning"]
    assert first["added_entries"] == ["skill"] and first["reuse_rate"] is None
    assert second["reused_entries"] == ["skill"] and second["reuse_rate"] == 1
    assert all(t["negative_transfer_rate"] is None for t in (first, second))


def test_negative_transfer_requires_exposure_and_a_matched_frozen_control():
    from alpha_agent.rigo.evaluation.v3.reports import compare_transfer

    class Regress(Method):
        def debug_task(self, task, model, tools, **kwargs):
            def debug(trial):
                trial.run_policy({"program": "win"})
                return {"experience_update": {"prior": "learned"}}

            task.run_debug_trial(debug)

        def run_trial(self, trial, *args, experience, **kwargs):
            regressed = experience.get("prior") and trial.observe()["observation"]["seed"] == 2
            trial.run_policy({"program": "miss" if regressed else "win"})
            return {}

    def control(**changes):
        config = plan(1, 2, ntasks=2, continual=False)
        config.update(changes)
        return run(Regress, config)

    active = run(Regress, plan(1, 2, ntasks=2, continual=True))
    frozen = control()
    saved = deepcopy((active, frozen))
    report = compare_transfer(active, frozen)
    assert report["negative_transfer_rate"] == report["loss_given_success"] == 0.5
    assert report["coverage"] == 0.5 and report["matched_test_trials"] == 2
    assert report["groups"][0]["losses"] == 1 and report["tasks"][0]["excluded"] == {"no_transfer": 2}
    assert saved == (active, frozen)
    for bad in (
        active,
        None,
        control(experience="other"),
        control(limits={**plan()["limits"], "max_calls": 2}),
        control(harness={"name": "fixture", "version": "1", "settings": {"other": True}}),
        run(Regress, plan(2, 2, ntasks=2)),
    ):
        assert compare_transfer(active, bad)["negative_transfer_rate"] is None
    for key in ("reset_digest", "control_contract", "tool_digest", "model_digest"):
        tampered = deepcopy(frozen)
        tampered["tasks"][1]["trials"][-1][key] = "wrong"
        subset = compare_transfer(active, tampered)
        assert subset["matched_test_trials"] == 1 and subset["negative_transfer_rate"] == 0
        assert subset["tasks"][1]["excluded"] == {key: 1}
