"""Public default, retired IDs and read-only legacy evidence for the v1 host."""

import pytest

from alpha_agent.rigo.app import harnesses
from alpha_agent.rigo.app.evidence import _verify_group
from alpha_agent.rigo.core.jsonio import write_json
from alpha_agent.rigo.drivers.chat import ChatClient, ChatProfile
from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.tools.bindings import ToolBindings, canonical_profile
from tests.fakes import FakeBackend, make_case

MOVE = {"arm": "arm", "position": [0.1, 0, 1]}


def test_default_is_cap_and_retired_configs_fail_before_model_io():
    config = {"backend": "alphagym", "simulator": {"env_id": "dual_franka", "env_task": "block_transfer"}}
    client = ChatClient(ChatProfile("https://test.invalid", "fixture"))
    method = harnesses.make_harness_run(config, model=client)
    assert method.kind == harnesses.describe()["kind"] == "cap"
    assert harnesses.harness_config(config)["tools"] == canonical_profile("matched-arm")
    assert all(harnesses.describe(kind)["prepare"] for kind in ("aspire", "rax"))
    for entry in ({"kind": "agentic_libero"}, {"settings": {"rsi": {"max_revisions_per_episode": 0}}}):
        for bind in (harnesses.harness_config, harnesses.make_harness_run):
            with pytest.raises(ValueError, match="Unknown harness|retired"):
                bind({**config, "harness": entry})
    with pytest.raises(ValueError, match="Unknown harness"):
        harnesses.describe("agentic_libero")
    assert not client.audit


@pytest.mark.parametrize("kind", ["agentic_libero", "cap"])
def test_matrix_can_still_verify_archived_evidence(kind, tmp_path):
    config = {
        "simulator": {"env_id": "dual_franka", "env_task": "block_transfer"},
        "harness": {"kind": kind, "settings": {}},
        "tools": "matched-arm",
        "recording": "turns",
    }
    resolved = {**config, "tools": canonical_profile(config["tools"])}
    write_json(tmp_path / "manifest.json", {"provenance": {"resolved_config": resolved}})
    value = {"model": {"revision": "pinned"}}
    _verify_group(tmp_path, "A", {"config": config}, value)
    with pytest.raises(ValueError, match="frozen plan"):
        _verify_group(tmp_path, "A", {"config": {**config, "harness": {"kind": "capx"}}}, value)


def test_newer_frames_do_not_rebind_an_older_decision():
    backend = FakeBackend()
    session = EpisodeSession(backend, make_case())
    port = harnesses.EpisodePort(session, ToolBindings(session.specs))
    old = port.observe()["observation"]["id"]
    session.dispatch({"request_id": "external", "observation_id": old, "tool": "ee_move", "args": MOVE})
    stale = port.call("ee_move", MOVE)["receipt"]
    assert stale["reason"] == "stale_observation" and len(backend.commands) == 1


def test_default_preflight_rejects_incompatible_vision_without_model_io():
    client = ChatClient(ChatProfile("https://test.invalid", "fixture"))
    method = harnesses.make_harness_run({"harness": {"settings": {"vision": True}}}, model=client)
    with pytest.raises(ValueError, match="image-capable"):
        method.preflight()
    assert not client.audit
