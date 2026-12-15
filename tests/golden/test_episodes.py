"""Freeze verifier, transport, and episode evidence before refactoring."""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json

import numpy as np
import pytest

from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge
from alpha_agent.rigo.app import episodes, session as application_session
from alpha_agent.rigo.eval import EvaluatorAnnex, FaultAdapter
from alpha_agent.rigo.recording import read_events, read_trace, validate_bundle
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.verify import PRE_PHASES, PreActionVerifier

from tests.fakes import FakeBackend, HOME, make_case
from .conftest import canonical_json, normalize


def move(request_id, position=(0.2, 0.0, 1.0), **overrides):
    return {
        "request_id": request_id,
        "tool": "ee_move",
        "args": {"arm": "arm", "position": list(position)},
        **overrides,
    }


@dataclass
class Scenario:
    actions: list
    statuses: tuple
    backend: dict = field(default_factory=dict)
    runtime: dict = field(default_factory=dict)
    case: dict = field(default_factory=dict)
    layer: str | None = None
    approvals: tuple = ()
    stop_during: bool = False
    finish: str = "policy_stop"


SCENARIOS = {
    "nominal_success": Scenario([move("move")], ("ok",), backend={"success_after": 1}, finish="native_boundary"),
    "preview_commit": Scenario([move("preview", phase="preview"), move("commit", proposal_id="$last")], ("ok", "ok")),
    "stale_proposal": Scenario(
        [
            move("preview", phase="preview"),
            move("mismatch", (0.3, 0.0, 1.0), proposal_id="$last"),
            move("advance"),
            move("expired", proposal_id="obs-0-proposal-0"),
            move("old-observation", observation_id="obs-0"),
        ],
        ("ok", "rejected", "ok", "rejected", "rejected"),
    ),
    "malformed_and_conflict": Scenario(
        [
            move(None),
            move("id"),
            move("id", observation_id="obs-0"),
            move("id", (0.4, 0.0, 1.0)),
        ],
        ("rejected", "ok", "ok", "rejected"),
    ),
    "approval_granted": Scenario([move("allow")], ("ok",), approvals=(True,)),
    "approval_declined": Scenario([move("deny")], ("rejected",), approvals=(False,)),
    "approval_edited": Scenario(
        [
            move("original"),
            move("edited", (0.3, 0.0, 1.0)),
        ],
        ("rejected", "ok"),
        approvals=("approval_superseded", True),
    ),
    "call_budget": Scenario(
        [move("last"), move("exhausted")], ("ok", "rejected"), runtime={"max_calls": 1}, finish="call_budget"
    ),
    "control_budget": Scenario(
        [move("last"), move("exhausted")], ("ok", "rejected"), runtime={"max_controls": 1}, finish="native_boundary"
    ),
    "wall_budget": Scenario(
        ["expire_wall", move("exhausted")], ("rejected",), runtime={"max_wall_s": 1}, finish="wall_budget"
    ),
    "interrupted": Scenario(
        [move("interrupted")],
        ("unknown",),
        backend={"outcomes": (RuntimeError("native acknowledgement lost"),)},
        finish="execution_outcome_unknown",
    ),
    "worker_timeout": Scenario(
        [move("timeout")],
        ("unknown",),
        backend={"outcomes": (TimeoutError("worker deadline elapsed"),)},
        finish="execution_outcome_unknown",
    ),
    "worker_crash": Scenario(
        [move("crash")],
        ("unknown",),
        backend={"outcomes": (BrokenPipeError("worker connection closed"),)},
        finish="execution_outcome_unknown",
    ),
    "operator_stop": Scenario(
        [move("active")],
        ("aborted",),
        backend={"outcomes": ({"controls": 3},)},
        stop_during=True,
        finish="operator_stop",
    ),
    "safe_recovery": Scenario(
        [
            move("abort"),
            move("unsafe-retry", intent={"decision": "recover"}),
            move("recover", HOME, intent={"decision": "recover"}),
        ],
        ("aborted", "rejected", "ok"),
        backend={"outcomes": ({"reason": "envelope_abort", "controls": 0},)},
    ),
    "injected_fault": Scenario(
        [move("fault"), move("recovery", intent={"decision": "recover"})],
        ("failed", "ok"),
        case={"faults": [{"kind": "tracking_stall", "trigger": {"tool": "ee_move", "nth": 1}}]},
    ),
    "irreversible_release": Scenario(
        [
            {"tool": "gripper_set", "request_id": "drop", "args": {"arm": "arm", "width_m": 0.08}},
        ],
        ("rejected",),
        backend={"held": "fixture"},
    ),
    **{f"verifier_{layer}_exception": Scenario([move("caught")], ("rejected",), layer=layer) for layer in PRE_PHASES},
}


def _raise_verifier(*_):
    raise RuntimeError("fixture verifier raised")


def _approver(scenario):
    answers = iter(scenario.approvals)
    return lambda *_: next(answers)


def _exercise(scenario, session, backend, *, bridge=None, stop=None):
    calls, replies = [], []
    for action in scenario.actions:
        if action == "expire_wall":
            session._budget.started -= 2
            continue
        previous = session.observation["id"]
        call = {"observation_id": previous, **action}
        if call.get("proposal_id") == "$last":
            call["proposal_id"] = calls[-1]["proposal"]["proposal_id"]
        if scenario.stop_during:
            backend.on_tick = lambda _step: stop()
        if bridge is None:
            receipt = session.dispatch(call)
        else:
            args = {key: value for key, value in call.items() if key != "tool"}
            reply = bridge.call(call["tool"], args)
            receipt = reply.structuredContent["receipt"]
            replies.append(
                {
                    "is_error": reply.isError,
                    "episode_finished": reply.structuredContent["episode_finished"],
                    "observation_id": reply.structuredContent["observation"]["id"],
                }
            )
        calls.append(receipt)
    assert tuple(receipt["status"] for receipt in calls) == scenario.statuses
    if scenario.layer:
        assert calls[-1]["reason"] == "check_unavailable"
        assert [item["layer"] for item in calls[-1]["verdicts"] if item["decision"] == "deny"] == [scenario.layer]
    return calls, replies


def _direct(scenario, case, *, use_mcp):
    backend = FakeBackend(**scenario.backend)
    events = []

    def emit(kind, payload, **fields):
        events.append({"kind": kind, "payload": payload, **fields})

    session = EpisodeSession(
        FaultAdapter(backend, case),
        case,
        annex=EvaluatorAnnex(case),
        event_sink=emit,
        event_clock=lambda: backend.clock,
        verifier=PreActionVerifier({scenario.layer: _raise_verifier}) if scenario.layer else None,
        step_approver=_approver(scenario) if scenario.approvals else None,
        **scenario.runtime,
    )

    def stop():
        session.event("operator.stop", {}, channel="operator")
        return backend.request_stop()

    persisted = []
    bridge = RigoBridge(session, on_finish=persisted.append) if use_mcp else None
    observation = bridge.call("observe", {}).structuredContent["observation"] if bridge else None
    receipts, replies = _exercise(scenario, session, backend, bridge=bridge, stop=stop)
    ack = bridge.call("finish", {}).structuredContent if bridge else None
    result = persisted[0] if bridge else session.finish()
    return normalize(
        {
            "receipts": receipts,
            "result": result,
            "events": events,
            "native_commands": backend.commands,
            "native_previews": backend.previews,
            "stop_modes": backend.stops,
        }
    ), normalize({"observe": observation, "call_replies": replies, "finish": ack})


def _restore_arrays(value, arrays):
    if isinstance(value, dict):
        if set(value) == {"ndarray"}:
            return arrays[value["ndarray"]]
        return {key: _restore_arrays(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_arrays(item, arrays) for item in value]
    return value


def _hosted(scenario, case, tmp_path, monkeypatch):
    root = tmp_path / "episode"
    backend = FakeBackend(**scenario.backend)

    @contextmanager
    def open_worker(name, config, *, stderr, **hooks):
        stderr.write_text("fixture worker stderr\n", encoding="utf-8")
        try:
            yield backend
        finally:
            backend.close()

    monkeypatch.setattr(episodes, "open_registered_worker", open_worker)
    if scenario.layer:

        def make_session(*args, **kwargs):
            kwargs["services"] = replace(
                kwargs["services"], verifier=PreActionVerifier({scenario.layer: _raise_verifier})
            )
            return EpisodeSession(*args, **kwargs)

        monkeypatch.setattr(application_session, "EpisodeSession", make_session)
    with episodes.hosted_episode(
        {"backend": "alphagym", "recording": "turns", "runtime": scenario.runtime},
        case,
        root,
        driver="python",
        approver=_approver(scenario) if scenario.approvals else None,
        step_mode=bool(scenario.approvals),
    ) as episode:
        receipts, _ = _exercise(scenario, episode.session, backend, stop=episode.stop)
        result = episode.finish()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    validity = validate_bundle(root)
    assert validity == {"valid": True, "complete": result["status"] == "completed", "errors": []}
    events = read_events(root, incomplete=not manifest["complete"])
    trace = read_trace(root)
    if "arrays.npz" in manifest["files"]:
        with np.load(root / "arrays.npz", allow_pickle=False) as arrays:
            trace = _restore_arrays(trace, arrays)
    index = manifest.pop("files")
    volatile = {
        "trace.json.gz": trace,
        "events.jsonl": events,
        **{
            name: json.loads((root / name).read_text(encoding="utf-8"))
            for name in ("result.json", "evaluator-annex.json")
        },
    }
    for name, value in volatile.items():
        if name in index:
            payload = canonical_json(normalize(value)).encode()
            index[name] = {"bytes": len(payload), "sha256": sha256(payload).hexdigest()}
    return normalize(
        {
            "receipts": receipts,
            "result": result,
            "events": events,
            "trace": trace,
            "manifest": manifest,
            "file_index": index,
        }
    )


@pytest.mark.parametrize("name", SCENARIOS)
def test_episode_golden(name, tmp_path, monkeypatch, golden):
    monkeypatch.delenv("RIGO_MANAGED_POLICY", raising=False)
    scenario = SCENARIOS[name]
    case = make_case(name, **scenario.case)
    python, _ = _direct(scenario, case, use_mcp=False)
    mcp, wire = _direct(scenario, case, use_mcp=True)
    assert python == mcp
    assert python["result"]["reason"] == scenario.finish
    hosted = _hosted(scenario, case, tmp_path, monkeypatch)
    assert hosted.pop("receipts") == python["receipts"]
    assert hosted.pop("result") == python["result"]
    assert hosted.pop("trace") == python["result"]["history"]
    direct_events = python.pop("events")
    hosted_event_payloads = [
        {key: value for key, value in event.items() if key not in {"episode", "schema", "seq", "version"}}
        for event in hosted["events"]
    ]
    if direct_events != hosted_event_payloads:
        assert scenario.approvals
        python["events"] = direct_events
    golden(f"episodes/{name}", {"python_and_mcp": python, "mcp": wire, "hosted": hosted})
