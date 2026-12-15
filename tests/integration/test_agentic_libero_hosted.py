"""Exercise the installed agentic-libero port with the real Rigo host and HTTP protocol."""

from contextlib import contextmanager
import json
from types import SimpleNamespace

import httpx
import pytest

from alpha_agent.integrations.harnesses import agentic_libero
from alpha_agent.rigo.app import episodes, harnesses
from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.drivers.chat import ChatClient, ChatProfile
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.tools.bindings import ToolBindings
from tests.fakes import FakeBackend, make_case


pytestmark = pytest.mark.cross_repo

MOVE = {"arm": "arm", "position": [0.1, 0, 1]}
STEPS = [{"tool": "ee_move", "args": MOVE}]


@pytest.fixture(scope="module", autouse=True)
def require_hosted_cap():
    # Resolve after marker selection so an independent host checkout collects cleanly.
    pytest.importorskip("cap_harness.hosted", reason="Install agentic-on-liberopro for the cross-repository contract")


def _client(actions, requests):
    replies = iter(actions)

    def request(req):
        body = json.loads(req.content)
        requests.append(body)
        if body.get("tool_choice") == "required":
            name, args = "acknowledge", {"color": "blue"}
        else:
            name, args = next(replies)
        function = {"name": name, "arguments": json.dumps(args)}
        message = {"tool_calls": [{"id": "0", "type": "function", "function": function}]}
        choice = {"message": message, "finish_reason": "tool_calls"}
        return httpx.Response(200, json={"model": "fixture", "choices": [choice], "usage": {"total_tokens": 2}})

    return ChatClient(
        ChatProfile("https://test.invalid", "fixture", images=True, tool_calls=True),
        transport=httpx.MockTransport(request),
    )


def _run(monkeypatch, tmp_path, actions, *, limit=0, backend=None, max_turns=10):
    requests = []
    client = _client(actions, requests)
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
        "harness": {"settings": {"max_turns": max_turns, "rsi": {"max_revisions_per_episode": limit}}},
        "recording": "off",
    }
    backend = backend or FakeBackend()

    @contextmanager
    def worker(*_args, **_kwargs):
        yield backend

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    monkeypatch.setattr(harnesses, "open_backend", worker)
    method = harnesses.make_harness_run(config, model=client)
    assert method.kind == "agentic_libero" and method.tool_settings == {"profile": "matched-arm"}
    config = harnesses.harness_config(config)
    case = make_case()
    method.prepare(config, [case], tmp_path / "run", partition="development")
    with episodes.hosted_episode(config, case, tmp_path / "episode", driver=method.kind) as episode:
        result = method.drive(episode)
        final = episode.finish()
    assert backend.reset_count == 1
    assert "evaluator_annex" not in json.dumps(requests) and "ground_truth" not in json.dumps(requests)
    assert requests[0]["tool_choice"] == "required"
    assert len(result["model_completions"]) == len(requests) - 1
    return result, final, requests


def test_sandbox_activation_preserves_episode_receipts_and_budget(monkeypatch, tmp_path):
    backend = FakeBackend(outcomes=[{"reason": "missed"}], success_after=2)
    edit = {"task_plan": "Use measured state", "experience_prompt": "Check the target", "skill_program": STEPS}
    actions = [("ee_move", MOVE), ("revise", edit), ("run_skill", {})]
    result, final, requests = _run(monkeypatch, tmp_path, actions, limit=1, backend=backend)
    assert final["score"]["success"] is True and result["turns"] == 3
    assert len(backend.commands) == len(result["receipts"]) == 2
    first, second = result["receipts"]
    assert first["observation_id"] == second["input_observation_id"]
    assert second["skill_sha256"] == fingerprint(edit) == result["rsi"]["active_sha256"]
    (revision,) = result["rsi"]["revisions"]
    assert revision["evidence"]["request_id"] == first["request_id"]
    assert revision["evidence"]["reason"] == "missed"
    assert revision["candidate"] == edit and revision["decision"] == "activated"
    functions = {item["function"]["name"] for item in requests[-1]["tools"]}
    assert "run_skill" in functions and "revise" not in functions
    assert result["rsi"]["promotion"] == "independent_review"


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_rejected_revisions_cost_quota_without_dispatch(monkeypatch, tmp_path, limit):
    actions = [("revise", {"budget": 200}), ("revise", {"skill_program": [{"tool": "reset", "args": {}}]})]
    actions.extend([("revise", {"task_plan": "retry"}), ("run_skill", {}), ("finish", {})])
    result, final, _ = _run(monkeypatch, tmp_path, actions, limit=limit)
    assert result["rsi"]["revisions_used"] == limit
    assert all(record["decision"] == "rejected" for record in result["rsi"]["revisions"])
    assert result["rsi"]["active_sha256"] == fingerprint({})
    assert result["explicit_finish"] and not result["executed_requests"]
    assert final["score"]["success"] is False


def test_rollback_uses_a_revision_and_disables_the_previous_skill(monkeypatch, tmp_path):
    actions = [("revise", {"skill_program": STEPS}), ("revise", {"rollback_to": fingerprint({})}), ("run_skill", {})]
    result, _, _ = _run(monkeypatch, tmp_path, actions, limit=2, max_turns=3)
    assert result["error"] == "decision_budget_exhausted" and not result["executed_requests"]
    first, second = result["rsi"]["revisions"]
    assert second["parent_sha256"] == first["candidate_sha256"]
    assert result["rsi"]["active_sha256"] == fingerprint({})


def test_n_revisions_do_not_reset_a_measured_attempt(monkeypatch, tmp_path):
    actions = [("ee_move", MOVE), *(("revise", {"task_plan": f"plan {i}"}) for i in range(3))]
    result, _, _ = _run(monkeypatch, tmp_path, actions, limit=3, max_turns=4)
    assert result["rsi"]["revisions_used"] == 3
    assert len(result["executed_requests"]) == 1
    assert result["stop_reason"] == "decision_budget_exhausted" and result["error"] is None
    assert all(entry["sandbox_verified"] for entry in result["rsi"]["revisions"])


def test_newer_frames_do_not_rebind_an_older_decision():
    backend = FakeBackend()
    session = EpisodeSession(backend, make_case())
    port = harnesses.EpisodePort(session, ToolBindings(session.specs))
    old = port.observe()["observation"]["id"]
    session.dispatch({"request_id": "external", "observation_id": old, "tool": "ee_move", "args": MOVE})
    stale = port.call("ee_move", MOVE)["receipt"]
    assert stale["reason"] == "stale_observation" and len(backend.commands) == 1


def test_physical_profile_never_activates_revisions():
    view = {"observation": {"id": "frame"}, "budgets": {"wall_s": 10, "calls": 3}}
    port = SimpleNamespace(simulation=False, finished=False, observe=lambda: view, finish=lambda: None)
    model = _client([("revise", {"task_plan": "change"}), ("finish", {})], [])
    settings = {"vision": False, "rsi": {"max_revisions_per_episode": 1}}
    result = agentic_libero.run_episode(port, model, SimpleNamespace(specs=[]), settings=settings)
    assert result["rsi"]["revisions"][0]["reason"] == "operator_approval_unavailable"
    assert result["rsi"]["active_sha256"] == fingerprint({})
    settings["rsi"]["activation"] = "sandbox_verified"
    with pytest.raises(ValueError, match="operator_approved"):
        agentic_libero.validate_settings(settings, simulation=False)


@pytest.mark.parametrize(
    "rsi",
    [
        {"max_revisions_per_episode": True},
        {"max_revisions_per_episode": -1},
        {"promotion": "automatic"},
        {"editable": ["model"]},
        {"budget": 99},
    ],
)
def test_invalid_revisions_fail_before_resolving_credentials(rsi):
    with pytest.raises(ValueError, match="rsi|RSI"):
        harnesses.make_harness_run({"harness": {"settings": {"rsi": rsi}}})


def test_preflight_rejects_incompatible_profile_without_model_io():
    client = ChatClient(ChatProfile("https://test.invalid", "fixture", images=True))
    method = harnesses.make_harness_run({}, model=client)
    with pytest.raises(ValueError, match="structured tool calls"):
        method.preflight()
    assert not client.audit
    assert harnesses.describe()["mode"] == "online"
    assert all(harnesses.describe(kind)["prepare"] for kind in ("aspire", "rax"))
