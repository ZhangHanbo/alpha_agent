"""Host-owned v2 skill dispatch. No model, worker or hardware connections."""

import json

import pytest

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
    harness = "sequence_fixture"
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


def _episode(*replies, cap=False, max_calls=5, revisions=1):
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
        {"max_calls": max_calls},
        {"seed": 1},
        revisions,
        lambda case: cls(tools, replies, calls),
        tools,
        None,
        None,
        None,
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
        harness="sequence_fixture",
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


@pytest.mark.parametrize("inspect", [False, True])
def test_explicit_recovery_uses_failed_child_receipt_and_expires_after_success(inspect):
    host, calls = _episode(FAIL, OK, OK, revisions=0)
    result = host.port.run_policy({"skill_program": [MOVE]})
    cause = result["last_receipt"]["request_id"]
    if inspect:
        host.port.call("observe", {}, observation_id=host.port.observe()["observation"]["id"])
    view = host.port.observe()
    (pending,) = view["recovery_causes"]
    assert pending["request_id"] == cause
    assert set(pending) <= {"request_id", "status", "reason", "verification", "name"}
    with host.port.recovery(cause=cause, goal="reach target"):
        correction = host.port.call("move", MOVE["args"], observation_id=view["observation"]["id"])
    assert not host.port.observe()["recovery_causes"]
    assert len(calls) == 2 + int(inspect) and not host.row["revisions"]
    (recovery,) = host.row["recoveries"]
    assert recovery["source"] == "declared" and recovery["status"] == "recovered"
    assert recovery["cause"] == cause
    assert recovery["requests"] == [correction["receipt"]["request_id"]]


CHANGED = {"tool": "move", "args": {"target": 2}}


def test_explicit_restart_expires_recovery_and_trial_ids():
    host, calls = _episode(FAIL, OK)
    result = host.port.run_policy({"skill_program": [MOVE]})
    cause = result["last_receipt"]["request_id"]
    assert host.port.run_policy({"skill_program": [CHANGED]}, mode="restart")["program_ok"]
    assert host.row["debug_s"] > 0 and host.row["revisions"] == 1 and len(calls) == 2
    first, second = host.row["trials"]
    assert first["id"] != second["id"] and second["programs"][0]["mode"] == "restart"
    view = host.port.observe()
    assert view["recovery_causes"] == []
    assert view["observation"]["trial_id"] == second["id"]
    with pytest.raises(ValueError, match="outstanding"):
        with host.port.recovery(cause=cause, goal="move"):
            pytest.fail("A new trial cannot reuse a stale recovery cause")
    assert not host.row["recoveries"]


def test_rollback_is_charged_on_launch_and_recovery_is_still_allowed():
    host, calls = _episode(FAIL, FAIL, FAIL, OK, revisions=2)
    for step in [MOVE, CHANGED, MOVE]:
        result = host.port.run_policy({"skill_program": [step]})
        assert result["started"]
    assert host.row["revisions"] == 2 and not host.port.remaining_budget["revisions"]
    assert not host.port.run_policy({"skill_program": [CHANGED]})["started"]
    with host.port.recovery(cause=result["last_receipt"]["request_id"], goal="reach"):
        host.port.call("move", MOVE["args"], observation_id=host.port.observe()["observation"]["id"])
    assert len(host.row["trials"]) == 1 and len(calls) == 4
    original, changed, restored = host.trial["programs"]
    assert original["digest"] == restored["digest"] != changed["digest"]
    assert [r["status"] for r in host.row["recoveries"]] == ["recovered"]
