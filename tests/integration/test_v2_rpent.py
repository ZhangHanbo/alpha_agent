"""RPent research bridge tests use only in-memory public Rigo ports."""

import json
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.evaluation import run_experiment
from alpha_agent.rigo.evaluation.adapters import make_harness
from alpha_agent.rigo.evaluation.rpent import RPent
from alpha_agent_sdk import HarnessV2


class Simulator:
    reset_digest = "task-initial-state"
    control_contract = "fixture"
    controls = 0

    def reset(self, case):
        self.controls = 0

    def observe(self):
        return {"observation": {"id": f"frame-{self.controls}", "instruction": "Align.", "cameras": {}}}

    def call(self, tool, args, *, observation_id):
        assert tool == "align" and args == {"x": 1}
        assert self.observe()["observation"]["id"] == observation_id
        self.controls += 1
        verified = self.controls == 2
        return {
            **self.observe(),
            "receipt": {
                "status": "ok" if verified else "failed",
                "verification": {"verdict": "met" if verified else "violated"},
                "native_score": {"private": "forbidden"},
            },
        }

    def score(self):
        return {"task_success": False}

    def close(self):
        pass


def _request(identity="one", frame="frame-0"):
    return "align", {"request_id": identity, "observation_id": frame, "args": {"x": 1}}


def _run(calls, *, cap=False, artifact=None, turns=10):
    messages = []
    replies = iter(calls)
    declarations = [
        {
            "name": "align",
            "description": "Align.",
            "parameters": {
                "type": "object",
                "required": ["x"],
                "properties": {"x": {"type": "integer"}},
                "additionalProperties": False,
            },
        }
    ]
    port = SimpleNamespace(
        specs=declarations, digest="fixture", program_format="cap" if cap else "ctx", resolve=lambda *a: a
    )

    class Planner:
        identity = {"name": "in-memory"}

        def complete(self, prompt, *, tools):
            messages.append(json.dumps(prompt))
            assert "forbidden" not in messages[-1]
            functions = {entry["function"]["name"]: entry["function"]["parameters"] for entry in tools}
            assert set(functions) == {"align", "observe", "finish"}
            assert ("intent" in functions["align"]["properties"]) is not cap
            assert functions["align"]["properties"]["args"] == declarations[0]["parameters"]
            name, args = next(replies)
            return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}

    result = run_experiment(
        {"cases": [{"seed": 1}], "revision_limits": [0], "settings": {"max_turns": turns}},
        backend_factory=lambda _: Simulator(),
        model_factory=Planner,
        harness_factory=lambda: make_harness("rpent"),
        tools=port,
        artifact=artifact,
        experience={"hint": "Look twice."},
    )
    return result["episodes"][0], messages


@pytest.mark.parametrize("cap", [False, True])
def test_rpent_finish_is_advisory_and_retry_has_verified_evidence(cap):
    assert isinstance(RPent(), HarnessV2)
    advisory = {"status": "success", "summary": "Aligned."}
    row, history = _run(
        [("observe", {}), _request(), _request(), _request("two", "frame-1"), ("finish", advisory)], cap=cap
    )
    assert row["status"] == "completed", row.get("error")
    assert row["outcome"]["native_planner"] is False
    assert row["outcome"]["finish"] == advisory and row["task_success"] is False
    assert row["model_calls"] == 5 and row["calls"] == row["controls"] == 2
    assert row["revisions"] == 0 and row["recoveries"][0]["status"] == "recovered"
    assert "Look twice." in history[0] and "failed" in history[-1]


@pytest.mark.parametrize(
    "call",
    [
        ("finish", {"status": "success"}),
        ("reset", {}),
        ("align", {"args": {"x": 1}}),
        ("align", {"request_id": "one", "observation_id": "frame-0", "args": {"x": False}}),
        _request(frame="stale"),
    ],
)
def test_rpent_rejects_unknown_actions_malformed_requests_and_stale_views(call):
    row, _ = _run([call])
    assert row["status"] == "failed" and row["calls"] == row["controls"] == 0


def test_rpent_rejects_frozen_input_and_stops_at_the_decision_budget():
    row, _ = _run([], artifact={"program": "pass"})
    assert row["status"] == "failed" and not row["model_calls"]
    row, _ = _run([("observe", {})], turns=1)
    assert row["termination_reason"] == "decision_budget_exhausted"
    assert row["model_calls"] == 1 and not row["calls"]
