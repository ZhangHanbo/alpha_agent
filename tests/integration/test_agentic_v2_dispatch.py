"""Agentic Libero v2 and Rigo skill dispatch. No model, worker or hardware connections."""

import json

import pytest

from alpha_agent.rigo.evaluation import agentic, run_experiment
from alpha_agent.rigo.evaluation.adapters import make_harness
from alpha_agent.rigo.evaluation.episode import Episode
from alpha_agent.rigo.evaluation.model import public_feedback


class Tools:
    specs = [
        {
            "name": "move",
            "description": "Move",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "integer"}},
                "required": ["target"],
                "additionalProperties": False,
            },
        },
        {
            "name": "observe",
            "description": "Inspect scene",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            "effect": "read",
        },
    ]

    def resolve(self, name, args):
        if name == "observe" and args == {}:
            return name, args
        if name != "move" or set(args) != {"target"} or type(args["target"]) is not int:
            raise ValueError("Invalid move")
        return name, args


class Scene:
    finished = False
    controls = 0
    reset_digest = "same-scene"
    harness = "agentic_libero"
    capture = "a" * 32

    def __init__(self, tools, replies, calls):
        self.tools, self.replies, self.calls = tools, replies, calls

    def begin_episode(self, episode_id, trial_id):
        self.trial_id = trial_id

    def reset(self, case):
        pass

    def observe(self):
        return {"observation": {"id": f"{self.trial_id}.{self.controls}", "trial_id": self.trial_id}}

    def call(self, name, args, *, observation_id):
        assert observation_id == self.observe()["observation"]["id"]
        self.calls.append((name, args, observation_id))
        self.controls += 1
        status, verdict = next(self.replies)
        receipt = {
            "status": status,
            "verification": {"verdict": verdict},
            "artifacts": [{"id": self.capture}],
            "data": {"reward": 1, "path": "private"},
        }
        return {**self.observe(), "receipt": receipt}

    def run_policy(self, *args, **kwargs):
        pytest.fail("Host dispatched a sequence as an opaque program")

    def score(self):
        return {"task_success": False}

    def close(self):
        pass


OK = ("ok", "met")
FAIL = ("failed", "violated")
MOVE = {"tool": "move", "args": {"target": 1}}
CAPTURE = {"tool": "observation.capture", "args": {"camera": "wrist"}}
SEGMENT = {"tool": "sam3.segment_text", "args": {"capture_id": "$0.artifacts.0.id", "prompt": "box"}}


def _episode(*replies, cap=False, max_calls=5):
    tools = Tools()
    cls = Scene
    if cap:
        backend = pytest.importorskip("cap_harness.hosted.cap_backend")
        tools = backend.CAPTools("libero-pro", "fixture")

        class CAPScene(Scene):
            _steps = backend.CAPBackend._steps
            preflight = backend.CAPBackend.preflight

        cls = CAPScene
    calls = []
    replies = iter(replies)
    host = Episode(
        {"max_calls": max_calls}, {"seed": 1}, 1, lambda case: cls(tools, replies, calls), tools, None, None, None
    )
    host.spec = {"supports_debugging": True, "supports_recovery": True}
    host.new_trial()
    return host, calls


@pytest.mark.parametrize("cap", [False, pytest.param(True, marks=pytest.mark.cross_repo)])
@pytest.mark.parametrize("second", [FAIL, ("ok", "inconclusive"), ("ok", "violated"), ("failed", "met")])
def test_skill_stops_on_unverified_step_and_replay_does_not_recharge(cap, second):
    host, calls = _episode(OK, second, cap=cap)
    artifact = {"skill_program": [CAPTURE, SEGMENT, CAPTURE] if cap else [MOVE] * 3}
    result = host.port.run_policy(artifact, request_id="skill")
    assert not result["program_ok"] and result["failed_step"] == 1
    assert result["steps_executed"] == result["tool_calls"] == host.row["calls"] == len(calls) == 2
    assert result["last_receipt"] == result["receipts"][-1]
    assert len({r["request_id"] for r in result["receipts"]}) == 2
    assert [r["request_id"] for r in result["receipts"]] == [r["request_id"] for r in host.trial["tools"]]
    assert host.trial["programs"][0]["receipts"] == result["receipts"]
    assert calls[0][2] != calls[1][2]
    if cap:
        assert calls[1][1]["capture_id"] == Scene.capture
    feedback = json.loads(public_feedback(result))
    assert feedback["receipts"] == result["receipts"] and feedback["last_receipt"]["data"] == {}
    assert host.port.run_policy(artifact, request_id="skill") == result
    with pytest.raises(ValueError, match="Conflicting"):
        host.port.run_policy(artifact, request_id="skill", mode="restart")
    assert host.row["calls"] == len(calls) == 2 and len(host.trial["programs"]) == 1


@pytest.mark.parametrize("cap", [False, pytest.param(True, marks=pytest.mark.cross_repo)])
def test_invalid_and_over_budget_sequences_never_launch(cap):
    host, calls = _episode(OK, cap=cap, max_calls=2)
    step = CAPTURE if cap else MOVE
    invalid = SEGMENT if cap else {"tool": "move", "args": {"target": "bad"}}
    for steps in ([], [invalid], [step] * 3, [step, {"tool": "bad", "args": {}}]):
        assert not host.port.run_policy({"skill_program": steps})["started"]
    assert not calls and not host.trial["programs"] and not host.row["calls"]
    assert host.port.run_policy({"skill_program": [step]})["program_ok"]
    assert host.row["calls"] == 1 and not host.row["revisions"]


@pytest.mark.cross_repo
def test_cap_dynamic_inputs_validate_at_the_step_and_never_cross_invocations():
    host, calls = _episode(OK, OK, OK, cap=True)
    fixed = {"tool": SEGMENT["tool"], "args": {**SEGMENT["args"], "capture_id": Scene.capture}}
    assert not host.port.run_policy({"skill_program": [CAPTURE, fixed]})["started"]
    skill = {"skill_program": [CAPTURE, SEGMENT]}
    assert host.port.run_policy(skill)["program_ok"]
    host.backend.capture = "invalid"
    result = host.port.run_policy(skill)
    assert not result["program_ok"] and result["failed_step"] == 1
    assert len(result["receipts"]) == 1 and "capture_id" in result["error"]
    assert len(calls) == host.row["calls"] == 3
    assert not host.row["revisions"]


@pytest.mark.cross_repo
def test_cap_command_completion_does_not_verify_a_physical_effect(tmp_path):
    cap = pytest.importorskip("cap_harness.hosted.cap_backend")
    tools = cap.CAPTools("libero-pro", "fixture")
    calls = []

    class OfflineCAP(cap.CAPBackend):
        def reset(self, case):
            self.state = {"step": 0, "revision": 0}
            self.reset_digest = "fixture"

        def _request(self, op, args):
            assert op == "tool" and args["expected_revision"] == 0
            calls.append(args["name"])
            self.state = {"step": 1, "revision": 1}
            return {"data": {"ok": True, "task_success": True}, "state": self.state}

    backend = OfflineCAP(
        runtime=None,
        root=tmp_path,
        env=None,
        tools=tools,
        worker_factory=None,
        events=None,
        video=None,
        cancelled=lambda: False,
        harness="agentic_libero",
        profile="fixture",
    )
    host = Episode({}, {"seed": 1}, 1, lambda case: backend, tools, None, None, None)
    host.new_trial()
    motion = {"tool": "simulation.gripper", "args": {"action": "close"}}
    skill = {"skill_program": [motion, CAPTURE]}
    with pytest.raises(ValueError, match="host"):
        backend.run_policy(skill, on_start=lambda: pytest.fail("Backend-owned launch"))
    result = host.port.run_policy(skill)
    assert not result["program_ok"] and result["failed_step"] == 0
    assert calls == ["simulation.gripper"] and host.row["calls"] == 1
    assert result["last_receipt"]["status"] == "ok"
    assert result["last_receipt"]["verification"]["verdict"] == "inconclusive"
    assert "task_success" not in public_feedback(result)
    assert host.port.observe()["observation"]["scene_revision"] == 1


def _agentic(monkeypatch, actions, replies, *, settings=None, seeds=(1,), revision_limit=1):
    pytest.importorskip("cap_harness.hosted.v2")
    monkeypatch.setattr(agentic, "_verify", lambda *args: True)
    tools = Tools()
    actions, replies = iter(actions), iter(replies)
    history, calls = [], []

    class Model:
        identity = {"fixture": True}

        def complete(self, messages, *, tools):
            view = json.loads(messages[-1]["content"])
            history.append((view, {item["function"]["name"] for item in tools}))
            action = next(actions)
            if callable(action):
                action = action(view)
            batch = action if isinstance(action, list) else [action]
            return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}} for name, args in batch]}

    rows = run_experiment(
        {"cases": [{"seed": seed} for seed in seeds], "revision_limits": [revision_limit], "settings": settings or {}},
        harness_factory=lambda: make_harness("agentic_libero"),
        backend_factory=lambda case: Scene(tools, replies, calls),
        model_factory=Model,
        tools=tools,
    )["episodes"]
    assert all(row["status"] == "completed" for row in rows), [row.get("error") for row in rows]
    return rows, history, calls


DRAFT = ("revise", {"skill_program": [MOVE]})
RUN = ("run_skill", {})
FINISH = ("finish", {})


@pytest.mark.cross_repo
def test_initial_draft_is_generation_and_drafts_expire_between_episodes(monkeypatch):
    rows, history, calls = _agentic(monkeypatch, [DRAFT, RUN, FINISH, RUN, FINISH], [OK], seeds=(1, 2))
    assert rows[0]["initial_generation_s"] > 0
    assert rows[0]["debug_s"] == rows[0]["revisions"] == 0
    assert history[2][0]["last_receipt"]["verification"]["verdict"] == "met"
    assert history[3][0]["working_state"]["active"] == {} and "last_receipt" not in history[3][0]
    assert history[4][0]["working_state"]["last_decision"]["reason"] == "no_active_skill"
    assert rows[1]["calls"] == 0 and len(calls) == 1


@pytest.mark.cross_repo
def test_explicit_recovery_uses_the_failed_child_receipt(monkeypatch):
    def recover(view):
        return "recover", {"cause": view["last_receipt"]["request_id"], "goal": "reach target", **MOVE}

    (row,), history, _ = _agentic(monkeypatch, [DRAFT, RUN, recover, FINISH], [FAIL, OK], revision_limit=0)
    assert row["calls"] == 2 and not row["revisions"] and not row["task_success"]
    (recovery,) = row["recoveries"]
    assert recovery["source"] == "declared" and recovery["status"] == "recovered"
    assert recovery["cause"] == history[2][0]["last_receipt"]["request_id"]
    assert recovery["requests"] == [history[3][0]["last_receipt"]["request_id"]]


@pytest.mark.cross_repo
def test_recovery_cause_survives_an_intervening_read_then_expires(monkeypatch):
    def recover(view):
        (cause,) = view["working_state"]["recovery_causes"]
        assert cause["request_id"] != view["last_receipt"]["request_id"]
        assert set(cause) <= {"request_id", "status", "reason", "verification", "name"}
        return "recover", {"cause": cause["request_id"], "goal": "reach target", **MOVE}

    actions = [DRAFT, RUN, ("observe", {}), recover, FINISH]
    (row,), history, _ = _agentic(monkeypatch, actions, [FAIL, OK, OK])
    assert len(row["recoveries"]) == 1 and row["recoveries"][0]["status"] == "recovered"
    assert row["recoveries"][0]["cause"] == history[2][0]["last_receipt"]["request_id"]
    assert history[-1][0]["working_state"]["recovery_causes"] == []


@pytest.mark.cross_repo
def test_explicit_restart_keeps_draft_but_expires_recovery_and_trial_ids(monkeypatch):
    changed = ("revise", {"skill_program": [{"tool": "move", "args": {"target": 2}}]})
    restart = ("run_skill", {"mode": "restart"})
    stale = {}

    def save_receipt(view):
        stale["cause"] = view["last_receipt"]["request_id"]
        return changed

    actions = [DRAFT, RUN, save_receipt, restart, lambda view: ("recover", {**stale, "goal": "move", **MOVE}), FINISH]
    (row,), history, calls = _agentic(monkeypatch, actions, [FAIL, OK])
    assert row["debug_s"] > 0 and row["revisions"] == 1 and len(calls) == 2
    first, second = row["trials"]
    assert first["id"] != second["id"] and second["programs"][0]["mode"] == "restart"
    assert history[4][0]["working_state"]["active"] == changed[1]
    assert history[4][0]["working_state"]["recovery_causes"] == []
    assert history[4][0]["observation"]["trial_id"] == second["id"]
    assert history[5][0]["working_state"]["last_decision"]["decision"] == "rejected"
    assert not row["recoveries"]


@pytest.mark.cross_repo
def test_draft_limit_is_independent_and_rejected_submissions_count(monkeypatch):
    actions = [[DRAFT, RUN], ("revise", {"invalid": True}), DRAFT, RUN, FINISH]
    (row,), history, calls = _agentic(monkeypatch, actions, [], settings={"rsi": {"max_submissions": 2}})
    report = row["outcome"]["rsi_submissions"]
    assert report["submitted"] == 2 and report["remaining"] == 0
    assert [r["reason"] for r in report["records"]] == ["multiple_calls", "field_not_editable"]
    assert "revise" not in history[2][1] and history[2][0]["working_state"]["remaining_revisions"] == 1
    assert history[3][0]["working_state"]["last_decision"]["reason"] == "submission_budget_exhausted"
    assert not calls and not row["revisions"]


@pytest.mark.cross_repo
def test_v2_settings_forbid_legacy_limits_without_changing_v1():
    v2 = pytest.importorskip("cap_harness.hosted.v2")
    from cap_harness import hosted

    assert v2.validate_settings({"max_turns": 5}, simulation=True)["rsi"]["max_submissions"] == 5
    for invalid in (-1, True, 0.1):
        with pytest.raises(ValueError, match="max_submissions"):
            v2.validate_settings({"rsi": {"max_submissions": invalid}}, simulation=True)
    for limit in (0, 2):
        settings = {"rsi": {"max_revisions_per_episode": limit}}
        assert hosted.validate_settings(settings, simulation=True)["rsi"]["max_revisions_per_episode"] == limit
        with pytest.raises(ValueError, match="max_revisions_per_episode"):
            v2.validate_settings(settings, simulation=True)


@pytest.mark.cross_repo
def test_agentic_rollback_is_charged_on_launch_and_recovery_is_still_allowed(monkeypatch):
    initial = {}

    def replace(view):
        initial["digest"] = view["working_state"]["active_sha256"]
        return "revise", {"skill_program": [{"tool": "move", "args": {"target": 2}}]}

    def rollback(view):
        return "revise", {"rollback_to": initial["digest"]}

    def recover(view):
        assert view["working_state"]["remaining_revisions"] == 0
        return "recover", {"cause": view["last_receipt"]["request_id"], "goal": "reach", **MOVE}

    (row,), _, _ = _agentic(
        monkeypatch,
        [DRAFT, RUN, replace, RUN, rollback, RUN, recover, FINISH],
        [FAIL, FAIL, FAIL, OK],
        revision_limit=2,
        settings={"rsi": {"max_submissions": 3}},
    )
    assert row["revisions"] == 2 and row["outcome"]["rsi_submissions"]["submitted"] == 3
    assert len(row["trials"]) == 1 and row["calls"] == 4
    original, changed, restored = row["trials"][0]["programs"]
    assert original["digest"] == restored["digest"] != changed["digest"]
    assert [r["status"] for r in row["recoveries"]] == ["recovered"]
