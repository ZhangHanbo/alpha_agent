"""Exercise constrained collection and replay admission without an external model."""

from copy import deepcopy
import io
import json
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.app import teacher
from alpha_agent.rigo.app import teacher_bindings
from alpha_agent.rigo.app.episodes import HostedEpisode
from alpha_agent.rigo.core.digest import file_sha256, fingerprint
from alpha_agent.rigo.drivers import external
from alpha_agent.rigo.eval import EvaluatorAnnex
from alpha_agent.rigo.eval.faults import FaultAdapter
from alpha_agent.rigo.learn import dataset, prepare
from alpha_agent.rigo.learn.teacher_evidence import (
    GRASP_MISS,
    TEACHER_AUDIT,
    TEACHER_LOG,
    TEACHER_PROOF,
    build_bound_teacher_proof,
    build_teacher_proof,
    calls_fingerprint,
    claude_requests,
    teacher_identity,
)
from alpha_agent.rigo.recording import EpisodeBundle
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge
from tests.fakes import FakeBackend
from tests.integration.test_rigo_training_data import CASE, PROVENANCE, SIMULATOR, _history, _result


_VERSION = "codex-cli 0.174.0"
_CASE = {**CASE, "split": "pretrain", "native_split": "pretrain", "task_id": "RestockBowls"}
_CONFIG = {"backend": "robocasa", "simulator": {"mobile_household": True}, "recording": "turns"}


def _event(tool, request_id=None, *, server="rigo"):
    return {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "status": "completed",
            "server": server,
            "tool": tool,
            "arguments": {"request_id": request_id} if request_id else {},
        },
    }


def _teacher_bundle(directory, case, result, *, recovery=None):
    bundle = EpisodeBundle(
        directory,
        case,
        driver="codex",
        mode="bounded_auto",
        recording="turns",
        provenance={**PROVENANCE, "simulator": SIMULATOR, "external_client": teacher_identity(_VERSION)},
    )
    bundle.emit("session.started")
    history = result["history"]
    for row in history:
        bundle.emit("call.received", request_id=row["call"]["request_id"])
    start = recovery["context_turns"] if recovery else 0
    log = directory / TEACHER_LOG
    log.parent.mkdir()
    events = [
        _event("observe"),
        *(_event(row["call"]["tool"], row["call"]["request_id"]) for row in history[start:]),
        _event("finish"),
    ]
    log.write_text("".join(json.dumps(event) + "\n" for event in events))
    proof = build_teacher_proof(directory, case, result, _VERSION, recovery)
    (directory / TEACHER_PROOF).write_text(json.dumps(proof))
    bundle.emit("session.finished")
    bundle.finalize(result)
    return directory


def test_combined_teacher_admission_requires_parent_and_preserves_failed_prefix(tmp_path):
    nominal = _result(_CASE)
    nominal["history"][0]["thinking"] = "uncurated thought"
    nominal["history"][0]["call"]["intent"] = {"decision": "execute", "note": "uncurated note"}
    parent = _teacher_bundle(tmp_path / "parent", _CASE, nominal)
    branch_case = {**_CASE, "id": "branch", "parent_case_id": _CASE["id"], "faults": [GRASP_MISS]}
    miss = deepcopy(nominal["history"][0])
    miss["receipt"].update(status="failed", reason="forced_grasp_miss")
    repair = _history()[0]
    repair["call"]["request_id"] = "teacher-repair"
    repair["receipt"]["request_id"] = "teacher-repair"
    branch_result = _result(branch_case, [miss, repair])
    branch_result["evaluator_annex"]["turns"][0]["injected_faults"] = [
        {**GRASP_MISS, "effect": {"native_miss_injected": True}}
    ]
    recovery = {
        "parent_case_id": _CASE["id"],
        "parent_manifest_sha256": file_sha256(parent / "manifest.json"),
        "prefix_sha256": calls_fingerprint([miss]),
        "context_turns": 1,
        "failed_grasp_request_id": "call-1",
    }
    branch = _teacher_bundle(tmp_path / "branch", branch_case, branch_result, recovery=recovery)
    catalog = [_CASE, branch_case]
    prepared = tmp_path / "prepared"
    output = prepare.prepare_data([parent, branch], prepared, train_cases=catalog, replay_bundle=lambda *_: True)
    assert output["counts"]["admitted"] == 2
    assert output["index"][0]["context_turns"] == 1
    episodes, _, _ = dataset.read_demonstrations(prepared)
    assert episodes.context_counts == (1, 0)
    assert episodes[0][0]["receipt"]["status"] == "failed"
    assert episodes[1][0]["call"]["intent"] == {"decision": "execute", "expectation": []}
    assert "thinking" not in episodes[1][0]
    orphan = prepare.prepare_data([branch], tmp_path / "orphan", train_cases=catalog, replay_bundle=lambda *_: True)
    assert orphan["counts"]["by_rejection"] == {"missing_verified_recovery_parent": 1}


def test_teacher_stream_drops_model_content_and_retains_audit(tmp_path):
    events = [
        {"type": "item.completed", "item": {"type": "reasoning", "text": "private thought"}},
        _event("grasp", "teacher-1"),
        {"type": "item.completed", "item": {"type": "command_execution", "command": "private shell"}},
    ]
    events[1]["item"]["result"] = {"text": "private image result"}
    lines = io.BytesIO("\n".join(map(json.dumps, events)).encode("utf-8"))
    log = tmp_path / "stdout.jsonl"
    emitted = []
    with log.open("wb") as output:
        external._stream_client(
            lines, output, SimpleNamespace(emit=lambda *args, **kwargs: emitted.append(args)), False
        )
    assert "private" not in log.read_text()
    assert external.audit_tool_use("codex", log)["other_tools"] == ["codex_item:command_execution"]
    assert [args[1]["tool"] for args in emitted] == ["grasp"]
    command = external._attached_command(
        "codex",
        "codex",
        cwd=tmp_path,
        url="http://127.0.0.1:1234/mcp",
        timeout=900,
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        prompt="test",
    )
    assert 'model_reasoning_effort="medium"' in command
    assert command[command.index("--model") + 1] == "gpt-6.2-sol"


def test_collection_cap_uses_first_qualified_case_and_rejects_held_out(tmp_path, monkeypatch):
    cases = [{**_CASE, "id": f"case-{i}"} for i in range(3)]
    used = []

    def collect(config, case, directory, timeout, parent, profiles, *, binding):
        assert binding.kind == "codex"
        used.append(case["id"])
        result = _result(case, success=len(used) == 2)
        result["evaluator_annex"] = EvaluatorAnnex(case).result(result["score"])
        return result, "qualified" if len(used) == 2 else "native_failure", SIMULATOR

    monkeypatch.setattr(teacher, "_collect_case", collect)
    monkeypatch.setattr(teacher_bindings, "preflight_teacher_cli", lambda _: ("codex", _VERSION))
    run = tmp_path / "run"
    summary, code = teacher.run_teacher_campaign(_CONFIG, cases, run, max_admitted=1)
    assert used == ["case-0", "case-1"]
    assert code == 0 and summary["demonstrations_verified"] == 1
    assert len(json.loads((run / "evaluation-plan.json").read_text())["inputs"]["ordered_cases"]) == 3
    with pytest.raises(ValueError, match="native training cases"):
        teacher.run_teacher_campaign(_CONFIG, [{**_CASE, "native_split": "target"}], tmp_path / "held-out")


@pytest.mark.parametrize(
    ("env_id", "test_split"),
    [("benchmark.robocasa365", "target"), ("benchmark.behavior_1k", "public_test")],
)
def test_wrapped_native_test_split_cannot_be_used_for_teacher_training(tmp_path, env_id, test_split):
    config = {"backend": "alphagym", "simulator": {"env_id": env_id}, "recording": "turns"}
    case = {**_CASE, "split": test_split, "native_split": test_split}
    output = tmp_path / "held-out"
    with pytest.raises(ValueError, match="native training cases"):
        teacher.run_teacher_campaign(config, [case], output)
    assert not output.exists()


def test_recovery_restores_verified_prefix_before_captured_miss(monkeypatch):
    grasp = _history()[0]
    probe = deepcopy(grasp)
    probe["call"] = {**probe["call"], "request_id": "probe", "tool": "focus_view"}
    result = _result(_CASE, [probe, grasp])
    realized = {"realized_reset_sha256": "a" * 64, "runtime_identity_sha256": "b" * 64, "tool_profile_sha256": "c" * 64}
    monkeypatch.setattr(teacher, "episode_provenance", lambda _: realized)
    history = []

    def dispatch(call):
        turn = deepcopy(result["history"][len(history)])
        assert call == turn["call"]
        if call["tool"] == "grasp":
            turn["receipt"].update(status="failed", reason="forced_grasp_miss")
        history.append(turn)
        return turn["receipt"]

    episode = SimpleNamespace(session=SimpleNamespace(dispatch=dispatch, history=history))
    recovery = teacher._restore_prefix(episode, (_CASE, result, realized, "d" * 64))
    assert recovery["context_turns"] == 2
    assert recovery["failed_grasp_request_id"] == "call-1"
    assert recovery["prefix_sha256"] == calls_fingerprint(history)
    with pytest.raises(ValueError, match="differs from its nominal parent"):
        teacher._restore_prefix(episode, (_CASE, result, {**realized, "realized_reset_sha256": "e" * 64}, "d" * 64))


def test_mobile_first_grasp_fault_arms_only_at_its_native_trigger():
    class MobileBackend(FakeBackend):
        def execute_bounded(self, name, args, **options):
            result = super().execute_bounded(name, args, **options)
            if result.get("reason") == "grasp_not_verified":
                return {**result, "reason": "forced_grasp_miss"}
            return result

    case = {**_CASE, "faults": [GRASP_MISS]}
    adapter = FaultAdapter(MobileBackend(), case, backend="robocasa")
    adapter.reset()
    assert adapter.backend.last_case.get("condition") is None
    assert adapter.events_since_last_turn() == []
    first = adapter.execute("grasp", {}, max_controls=3)
    assert first["controls"] > 0 and first["reason"] == "forced_grasp_miss"
    (injected,) = adapter.events_since_last_turn()
    assert injected["effect"]["native_miss_injected"]
    assert adapter.execute("grasp", {}, max_controls=3)["status"] == "ok"
    assert adapter.events_since_last_turn() == []


def test_teacher_mcp_finish_captures_the_student_policy_context():
    session = EpisodeSession(FakeBackend(), _CASE, tools="motion")
    bridge = RigoBridge(session, record_policy_view=True)
    assert not bridge.call("finish", {}).isError and bridge.explicit_finish
    (turn,) = session.history
    assert turn["call"] is None and turn["decision_source"] == "declared"
    assert turn["observation"]["rigo_context"]["contract"] == PROVENANCE["contract"]


def test_claude_teacher_binds_redacted_calls_and_replies(tmp_path):
    identity = {"driver": "claude", "version": "fixture-cli", "model": "fixture-model"}
    directory = tmp_path / "claude"
    bundle = EpisodeBundle(
        directory,
        _CASE,
        driver="claude",
        mode="bounded_auto",
        recording="turns",
        provenance={**PROVENANCE, "simulator": SIMULATOR, "teacher": identity},
    )
    result = _result(_CASE)
    call = result["history"][0]["call"]
    bundle.emit("session.started")
    bundle.emit("call.received", request_id=call["request_id"])
    requests = [{"tool": call["tool"], "request_id": call["request_id"]}]
    events = [
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "private reasoning"},
                    {
                        "type": "tool_use",
                        "id": "cl-1",
                        "name": f"mcp__rigo__{call['tool']}",
                        "input": {
                            "request_id": call["request_id"],
                            "args": {"private": "private arguments"},
                        },
                    },
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "cl-1", "content": "private images"},
                ]
            },
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "cl-2", "name": "mcp__rigo__finish", "input": {}},
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "cl-2", "is_error": False},
                ]
            },
        },
    ]
    log = directory / TEACHER_LOG
    log.parent.mkdir()
    with log.open("wb") as output:
        external._stream_client(
            io.BytesIO("\n".join(json.dumps(event) for event in events).encode()),
            output,
            bundle,
            capture_content=False,
            driver="claude",
        )
    assert "private" not in log.read_text()
    assert claude_requests(log) == (requests, True)
    assert external.audit_tool_use("claude", log)["rigo_only"]
    audit = {
        "teacher": identity,
        "prompt_sha256": fingerprint("prompt"),
        "executed_requests": requests,
        "explicit_finish": True,
    }
    (directory / TEACHER_AUDIT).write_text(json.dumps(audit))
    proof = build_bound_teacher_proof(directory, _CASE, result, identity)
    (directory / TEACHER_PROOF).write_text(json.dumps(proof))
    bundle.emit("session.finished")
    bundle.finalize(result)

    prepared = prepare.prepare_data([directory], tmp_path / "data", train_cases=[_CASE], replay_bundle=lambda *_: True)
    assert prepared["counts"]["admitted"] == 1
    assert prepared["index"][0]["source"]["teacher"] == identity
    codex = _teacher_bundle(tmp_path / "a-first-in-path-order", _CASE, _result(_CASE))
    preferred = prepare.prepare_data(
        [codex, directory],
        tmp_path / "preferred",
        train_cases=[_CASE],
        replay_bundle=lambda *_: True,
        teacher_order=("claude", "codex"),
    )
    assert preferred["index"][0]["source"]["teacher"] == identity
    assert preferred["rejections"][0]["teacher"]["driver"] == "codex"
    log.write_text("\n".join(map(json.dumps, events[:-1])))
    with pytest.raises(ValueError, match="lack terminal replies"):
        claude_requests(log)


def test_bound_api_proof_requires_explicit_finish_and_exact_requests(tmp_path):
    identity = {"driver": "api", "harness": {"method": "fixture"}}
    path = tmp_path / TEACHER_AUDIT
    path.parent.mkdir()
    result = _result(_CASE)
    call = result["history"][0]["call"]
    evidence = {
        "teacher": identity,
        "model_prompt_sha256": [fingerprint("prompt")],
        "prompt_sha256": fingerprint([fingerprint("prompt")]),
        "executed_requests": [{"tool": call["tool"], "request_id": call["request_id"]}],
        "explicit_finish": True,
    }
    for alteration, message in (
        ({"explicit_finish": False}, "explicitly finish"),
        ({"executed_requests": [{"tool": "foreign", "request_id": "rogue"}]}, "differ"),
    ):
        path.write_text(json.dumps({**evidence, **alteration}))
        with pytest.raises(ValueError, match=message):
            build_bound_teacher_proof(tmp_path, _CASE, result, identity)
    path.write_text(json.dumps(evidence))
    assert build_bound_teacher_proof(tmp_path, _CASE, result, identity)["teacher"] == identity


def test_model_based_teacher_executes_native_plan_via_verified_tools(tmp_path):
    class PlannerFixture(FakeBackend):
        def execute_bounded(self, name, args, *, max_controls, envelope, lease):
            if name == "plan_task":
                assert max_controls == 0
                return {
                    "status": "ok",
                    "controls": 0,
                    "evidence": {
                        "planner": "fixture",
                        "calls": [{"tool": "ee_move", "args": {"arm": "arm", "position": [0.05, 0.0, 1.0]}}],
                    },
                }
            return super().execute_bounded(name, args, max_controls=max_controls, envelope=envelope, lease=lease)

    adapter = PlannerFixture(capabilities={"ee_move", "plan_task"}, success_after=1)
    session = EpisodeSession(adapter, _CASE, tools="t08-planner")
    bundle = EpisodeBundle(tmp_path / "episode", _CASE, driver="pddlstream", mode="bounded_auto", recording="turns")
    episode = HostedEpisode(session, adapter, bundle)
    binding = teacher_bindings.TeacherBinding("pddlstream")
    with pytest.raises(ValueError, match="verified PDDLStream plan_task"):
        binding.drive(episode, 1)
    adapter.identity["task_solver_lock"] = {"commit": "fixture-lock"}
    teaching = binding.drive(episode, 1)
    assert teaching.status == "completed" and teaching.result["score"]["success"]
    assert [
        (turn["call"]["tool"], turn["receipt"]["execution"]["controls"]) for turn in teaching.result["history"]
    ] == [
        ("plan_task", 0),
        ("ee_move", 1),
    ]
    assert build_bound_teacher_proof(bundle.directory, _CASE, teaching.result, teaching.identity)["teacher"][
        "solver"
    ] == {
        "commit": "fixture-lock",
    }
    bundle.finalize(teaching.result)

    from alpha_agent.rigo.learn.demonstrations import replay_student_skills

    privileged = EpisodeSession(
        PlannerFixture(capabilities={"ee_move", "plan_task"}, success_after=1),
        _CASE,
        tools="t08-planner",
    )
    assert replay_student_skills(privileged, teaching.result) is None
    student = EpisodeSession(PlannerFixture(capabilities={"ee_move"}, success_after=1), _CASE, tools="motion")
    initial_calls = student.budgets["calls"]
    replay = replay_student_skills(student, teaching.result)
    assert replay["score"]["success"] and replay["controls"] == 1
    (turn,) = replay["history"]
    assert turn["call"]["tool"] == "ee_move"
    assert turn["observation"]["rigo_context"]["budgets"]["calls"] == initial_calls
    assert all(tool["name"] != "plan_task" for tool in turn["tools"])
    assert "wall_s" not in turn["receipt"]["budgets"]
    assert "duration_s" not in turn["receipt"]["execution"]
    assert teaching.result["history"][1]["receipt"]["execution"]["duration_s"] >= 0

    sensor_planning = EpisodeSession(
        PlannerFixture(capabilities={"ee_move", "plan_motion"}, success_after=1),
        _CASE,
        tools="t08-planner",
    )
    assert "plan_motion" in sensor_planning.specs
    assert replay_student_skills(sensor_planning, teaching.result)["score"]["success"]
