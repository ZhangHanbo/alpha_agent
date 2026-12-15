import base64
import io
import json
from pathlib import Path
import sys

import pytest


import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
from PIL import Image

from alpha_agent.rigo.interfaces.transports.mcp.legacy import RigoMcpBridge, serve_stdio
from alpha_agent.rigo.runtime.legacy_session import EpisodeSession

from tests.fakes import FakeBackend


def make_session(outcome=None):
    observations = {}
    for controls in (0, 1):
        camera = {
            "rgb": np.full((4, 5, 3), 30 + controls, dtype=np.uint8),
            "depth": np.ones((4, 5)),
            "intrinsics": np.eye(3),
            "camera_to_world": np.eye(4),
            "frame": "world",
            "hidden_labels": ["scored object"],
        }
        observations[controls] = {
            "cameras": {"front": camera},
            "proprio": [controls],
            "privileged": {"target": "scored object"},
        }
    backend = FakeBackend(
        capabilities={"ee_move", "grasp"},
        observations=observations,
        scores={0: {"oracle": "scored object"}, 1: {"oracle": "scored object"}},
        outcomes=[outcome if outcome is not None else {"controls": 1, "reason": "miss"}],
    )
    return EpisodeSession(backend, {"id": "bound-development-case"}, max_calls=8)


def action(request_id, observation_id, **args):
    return {"request_id": request_id, "observation_id": observation_id, "args": args}


def test_registry_schema_and_public_observation():
    session = make_session()
    bridge = RigoMcpBridge(session)
    specs = {spec.name: spec for spec in bridge.tool_specs()}
    assert set(specs) == {"observe", "finish", *(tool["name"] for tool in session.tools)}
    assert specs["observe"].annotations.readOnlyHint is True
    assert specs["finish"].annotations.readOnlyHint is False
    assert specs["finish"].annotations.idempotentHint is True
    for tool in session.tools:
        schema = specs[tool["name"]].inputSchema
        assert schema["properties"]["args"] == tool["parameters"]
        assert set(schema["required"]) == {"request_id", "observation_id", "args"}

    observed = bridge.call("observe", {})
    assert not observed.isError
    payload = observed.structuredContent
    assert payload["tool_profile_sha256"] == session.tool_profile_sha256
    assert payload["observation"]["id"] == "obs-0"
    assert payload["observation"]["proprio"] == [0]
    assert payload["observation"]["cameras"][0]["depth_available"]
    assert "scored object" not in json.dumps(payload)
    (image,) = [item for item in observed.content if item.type == "image"]
    with Image.open(io.BytesIO(base64.b64decode(image.data))) as rgb:
        np.testing.assert_array_equal(np.asarray(rgb), np.full((4, 5, 3), 30, dtype=np.uint8))


def test_action_receipt_replay_and_stale_observation():
    session = make_session()
    turns = []
    bridge = RigoMcpBridge(session, on_turn=lambda call, receipt: turns.append((call, receipt)))
    arguments = action("move", "obs-0", arm="arm", position=[0.1, 0.2, 0.3])
    moved = bridge.call("ee_move", arguments)
    assert moved.isError
    receipt = moved.structuredContent["receipt"]
    assert receipt["status"] == "failed" and receipt["reason"] == "miss"
    assert receipt["controls"] == 1
    assert moved.structuredContent["observation"]["id"] == "obs-1"
    assert bridge.call("ee_move", arguments).structuredContent["receipt"] == receipt

    stale = bridge.call("ee_move", action("stale", "obs-0", arm="arm", position=[0.1, 0.2, 0.3]))
    assert stale.isError and stale.structuredContent["receipt"]["status"] == "rejected"
    invalid = bridge.call("ee_move", action("invalid", "obs-1", arm="arm", position=[0.1]))
    assert invalid.isError and invalid.structuredContent["receipt"]["reason"] == "invalid_arguments"
    missing = bridge.call("ee_move", {"arm": "arm", "position": [0.1, 0.2, 0.3]})
    assert missing.isError and missing.structuredContent["reason"] == "invalid_envelope"
    assert session.observation["proprio"].tolist() == [1]
    assert [call["id"] for call, _ in turns] == ["move", "move", "stale", "invalid"]


def test_interrupted_action_marks_retained_camera_stale():
    session = make_session(RuntimeError("private collision diagnostics"))
    bridge = RigoMcpBridge(session)
    moved = bridge.call("ee_move", action("go", "obs-0", arm="arm", position=[0, 0, 0]))
    payload = moved.structuredContent
    assert moved.isError and payload["episode_finished"]
    assert payload["receipt"]["status"] == "interrupted"
    assert payload["observation"]["stale"]
    assert "private collision diagnostics" not in json.dumps(payload)
    assert session.result()["status"] == "infrastructure_error"


@pytest.mark.sim_alphagym
def test_pinned_alphagym_python_mcp_parity(legacy_alphagym):
    from alpha_agent.rigo.eval.benchmarks import cases_for
    from alpha_agent.rigo.app.registry import open_registered_worker as open_worker

    config = {**legacy_alphagym, "relay_guidance": True}
    case = next(
        case
        for case in cases_for("alphagym", "development", smoke=True)
        if case["id"] == "relay-10000-right_to_left-nominal"
    )
    limits = {"max_controls": 4, "max_controls_per_call": 4, "max_calls": 4}
    pixel = {"camera": "base_0_rgb", "pixel": [244, 118]}
    with open_worker("alphagym", config) as adapter:
        direct = EpisodeSession(adapter, case, **limits)
        instruction = direct.observation["instruction"]
        assert "two-arm tabletop relay" in instruction and "final goal pixel" in instruction
        target = direct.dispatch({"id": "project", "tool": "project_target", "args": pixel}, observation_id="obs-0")
        assert target["status"] == "ok" and target["controls"] == 0 and target["observation_id"] == "obs-0"
        args = {"arm": "right", "target": target["evidence"]["target"]}
        grasp = direct.dispatch({"id": "grasp", "tool": "grasp", "args": args}, observation_id="obs-0")
        assert grasp["controls"] == 4 and grasp["observation_id"] == "obs-1"
        direct_result = direct.result()

        transported = EpisodeSession(adapter, case, **limits)
        saved = []
        bridge = RigoMcpBridge(transported, on_finish=saved.append)
        specs = {tool.name: tool for tool in bridge.tool_specs()}
        assert set(specs) == {
            "observe",
            "finish",
            "focus_view",
            "project_target",
            "ee_move",
            "gripper_set",
            "grasp",
            "place",
        }
        for tool in direct.tools:
            assert specs[tool["name"]].inputSchema["properties"]["args"] == tool["parameters"]
        observed = bridge.call("observe", {}).structuredContent
        assert observed["observation"]["instruction"] == instruction
        assert observed["observation"]["id"] == "obs-0"
        assert observed["tool_profile_sha256"] == direct.tool_profile_sha256
        projected = bridge.call("project_target", action("project", "obs-0", **pixel)).structuredContent
        assert projected["receipt"] == target and projected["observation"]["id"] == "obs-0"
        moved = bridge.call("grasp", action("grasp", "obs-0", **args)).structuredContent
        assert moved["receipt"] == grasp and moved["observation"]["id"] == "obs-1"
        assert moved["episode_finished"] is True
        assert bridge.call("finish", {}).structuredContent == {"status": "ok", "episode_finished": True}
        (mcp_result,) = saved
        assert mcp_result["score"] == direct_result["score"]
        assert mcp_result["controls"] == direct_result["controls"] == mcp_result["score"]["control_steps"] == 4
        assert mcp_result["calls"] == direct_result["calls"] == 2


@pytest.mark.parametrize("explicit_finish", [False, True])
def test_stdio_round_trip_and_finish(tmp_path, explicit_finish):
    output = tmp_path / "episode.json"
    source = Path(__file__).resolve()
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(source), str(output)],
        cwd=source.parents[2],
        env={"PYTHONPATH": str(source.parents[2])},
    )

    async def connect():
        with anyio.fail_after(10):
            async with stdio_client(server) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    listed = await client.list_tools()
                    assert {tool.name for tool in listed.tools} >= {"observe", "finish", "ee_move"}
                    observed = await client.call_tool("observe", {})
                    view_id = observed.structuredContent["observation"]["id"]
                    moved = await client.call_tool("ee_move", action("go", view_id, arm="arm", position=[0, 0, 0]))
                    assert moved.structuredContent["receipt"]["controls"] == 1
                    if explicit_finish:
                        invalid = await client.call_tool("finish", {"score": True})
                        assert invalid.isError and not output.exists()
                        finished = await client.call_tool("finish", {})
                        assert not finished.isError and output.is_file()
                        assert finished.structuredContent == {"status": "ok", "episode_finished": True}
                        replay = await client.call_tool("finish", {})
                        assert replay.structuredContent == finished.structuredContent
                        blocked = await client.call_tool(
                            "ee_move",
                            action("late", "obs-1", arm="arm", position=[0, 0, 0]),
                        )
                        assert blocked.structuredContent["receipt"]["reason"] == "episode_finished"

    anyio.run(connect)
    result = json.loads(output.read_text())
    reason = "policy_stop" if explicit_finish else "client_eof"
    assert result == {"case_id": "bound-development-case", "reason": reason, "calls": 1}


if __name__ == "__main__":

    def persist(result):
        fields = {key: result[key] for key in ("case_id", "reason", "calls")}
        with Path(sys.argv[1]).open("x", encoding="utf-8") as stream:
            json.dump(fields, stream)

    serve_stdio(make_session(), on_finish=persist)
