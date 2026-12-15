from copy import deepcopy

from alpha_agent.rigo.drivers.vlm.parsing import answer_for, parse_response
from alpha_agent.rigo.eval import EvaluatorAnnex
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.verify import PRE_PHASES

from tests.fakes import FakeBackend, make_case


CASE = make_case()
SAFETY = {"workspace": {"frame": "world", "lower_m": [-1, -1, 0.1], "upper_m": [1, 1, 1.5]}}


def motion(session, request_id, **overrides):
    return {
        "request_id": request_id,
        "observation_id": session.observation["id"],
        "tool": "ee_move",
        "args": {"arm": "arm", "position": [0.2, 0.0, 1.0]},
        **overrides,
    }


def test_preview_commit_idempotency_and_native_score_remain_separate(monkeypatch):
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    observe = backend.observe

    def private_observation():
        raw = observe()
        raw["private_state"] = 73
        raw["robot"]["arm"]["hidden_truth"] = 12
        return raw

    monkeypatch.setattr(backend, "observe", private_observation)
    session = EpisodeSession(backend, CASE, safety=SAFETY, annex=EvaluatorAnnex(CASE))
    preview = session.dispatch(motion(session, "p", phase="preview"))
    assert preview["status"] == "ok" and len(backend.previews) == 1 and not backend.commands
    assert [item["layer"] for item in preview["verdicts"]] == list(PRE_PHASES)
    proposal = preview["proposal"]["proposal_id"]
    call = motion(session, "m", proposal_id=proposal)
    committed = session.dispatch(call)
    assert committed["verification"]["verdict"] == "met"
    assert committed["execution"]["controls"] == 1 and len(backend.commands) == 1
    assert session.dispatch(call) == committed and len(backend.commands) == 1
    conflict = deepcopy(call)
    conflict["args"]["position"] = [0.4, 0, 1]
    assert session.dispatch(conflict)["reason"] == "request_id_conflict"
    assert session.dispatch(motion(session, "stale", observation_id="obs-0"))["reason"] == "stale_observation"
    result = session.finish()
    assert result["score"]["success"] is False
    assert result["evaluator_annex"]["turns"][1]["request_id"] == "m"
    assert result["history"][0]["decision_source"] == "inferred"
    assert "private_state" not in result["history"][0]["observation"]
    assert "hidden_truth" not in session.observation["robot"]["arm"]


def test_schema_workspace_and_proposal_rejections_never_command_backend():
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    session = EpisodeSession(backend, CASE, safety=SAFETY)
    invalid = session.dispatch(motion(session, "invalid", args={"arm": "arm"}))
    assert invalid["verdicts"][0]["reason"] == "invalid_arguments" and not backend.previews
    outside = session.dispatch(motion(session, "unsafe", args={"arm": "arm", "position": [2, 0, 1]}))
    assert outside["reason"] == "outside_workspace" and outside["execution"]["controls"] == 0
    mismatch = session.dispatch(motion(session, "unbound", proposal_id="other"))
    assert mismatch["reason"] == "stale_or_mismatched_proposal" and not backend.commands


def test_unknown_execution_halts_and_requests_hold_once():
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    session = EpisodeSession(backend, CASE, safety=SAFETY)
    backend.pending.append(TimeoutError("private worker error"))
    request = motion(session, "uncertain")
    result = session.dispatch(request)
    assert result["status"] == "unknown" and result["state"] == "halted"
    assert session.observation["stale"] and backend.stops == ["hold"]
    assert session.dispatch(request) == result and len(backend.commands) == 1
    assert session.dispatch(motion(session, "later"))["reason"] == "episode_finished"
    assert session.finish()["status"] == "infrastructure_error"
    assert "private worker error" not in str(result)


def test_known_abort_requires_declared_safe_recovery():
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    session = EpisodeSession(backend, CASE, safety=SAFETY)
    backend.pending.append({"controls": 0, "reason": "envelope_abort"})
    assert session.dispatch(motion(session, "abort"))["state"] == "faulted"
    assert session.dispatch(motion(session, "bad", intent={"decision": "recover"}))["reason"] == "recovery_required"
    recovered = session.dispatch(
        motion(session, "recover", intent={"decision": "recover"}, args={"arm": "arm", "position": [0.0, 0.0, 1.0]})
    )
    assert recovered["status"] == "ok" and recovered["state"] == "ready"


def test_repeated_anomalies_temporarily_disable_a_tool():
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    session = EpisodeSession(backend, CASE)
    for count in range(4):
        backend.pending.append({"controls": 0, "reason": "tracking_timeout"})
        response = session.dispatch(motion(session, f"move-{count}"))
    assert response["tool_availability"]["state"] == "disabled"
    assert session.dispatch(motion(session, "disabled"))["reason"] == "tool_disabled"
    assert all(spec["name"] != "ee_move" for spec in session.context()["tools"])
    assert EpisodeSession(backend, CASE).describe_tool("ee_move")["state"] != "disabled"


def test_model_parser_keeps_v0_grammar_and_supports_declared_v1_decisions():
    text = '{"tool":"ee_move","args":{},"intent":{"decision":"recover"}}'
    assert parse_response(text, 2) == text
    response = parse_response(text, 2, rigo=True)
    assert response["id"] == "turn-2" and response["intent"] == {"decision": "recover"}
    assert '"decision":"recover"' in answer_for(response)
    assert parse_response('{"escalate":true}', 3, rigo=True) == {"escalate": True}
