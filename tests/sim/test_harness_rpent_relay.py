"""Opt-in parity of the RPent API loop and the local policy driver on AlphaGym Relay."""

from asyncio import get_running_loop
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from alpha_agent.rigo.eval.benchmarks import cases_for
from alpha_agent.rigo.app.episodes import hosted_episode
from alpha_agent.rigo.runtime.drive import ActorDriver, run_driver


RELAY_CASES = cases_for("alphagym", "development", smoke=True)


pytestmark = pytest.mark.sim_alphagym_v2


@pytest.fixture
def relay_config(alphagym_v2):
    return {
        "backend": "alphagym",
        "simulator": {**alphagym_v2, "task": "relay"},
        "tools": {"profile": "manipulation", "disable_providers": ["sam3"]},
        "runtime": {"max_calls": 64, "max_controls": 1600, "max_controls_per_call": 400},
        "recording": "off",
    }


def _stable_receipt(receipt):
    return {
        "status": receipt["status"],
        "reason": receipt.get("reason"),
        "observation_id": receipt["observation_id"],
        "controls": receipt["execution"]["controls"],
        "verification": receipt["verification"],
    }


def _assert_observation(metadata, images, expected):
    assert metadata["id"] == expected["id"]
    assert metadata["instruction"] == expected["instruction"]
    np.testing.assert_array_equal(metadata["proprio"], expected["proprio"])
    assert metadata["robot"] == expected["robot"]
    assert [camera["name"] for camera in metadata["cameras"]] == list(expected["cameras"])
    assert len(images) == len(metadata["cameras"])
    for view, image in zip(metadata["cameras"], images, strict=True):
        rgb = expected["cameras"][view["name"]]["rgb"]
        assert [view["height"], view["width"]] == list(rgb.shape[:2])
        with Image.open(BytesIO(image.data)) as decoded:
            np.testing.assert_array_equal(np.asarray(decoded), rgb)


@pytest.mark.rpent
@pytest.mark.parametrize("case", RELAY_CASES[:2], ids=[case["condition"] for case in RELAY_CASES[:2]])
def test_rpent_api_replays_the_native_relay_through_the_shared_contract(tmp_path, relay_config, case):
    pytest.importorskip("rpent.planner.api_loop")
    from pydantic_ai import BinaryContent, ModelRequest, ToolReturnPart, UserPromptPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel

    from alpha_agent.harness import HarnessWrapper
    from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge

    local_inputs = []
    with hosted_episode(relay_config, case, tmp_path / "local", driver="relay_teacher") as local:
        canonical_schema = {
            spec.name: spec.inputSchema for spec in RigoBridge(local.session).tool_specs() if spec.name != "finish"
        }

        def teacher(observation, tools, history):
            local_inputs.append((observation, tools))
            return local.adapter.oracle_act(observation, tools, history)

        expected = local.save(run_driver(local.session, ActorDriver(teacher), seed=case["seed"]))
        terminal_observation = local.session.observation

    assert expected["score"]["success"] is True
    if case["condition"] == "forced_miss":
        assert expected["score"]["forced_miss"] is True
        assert any(turn["decision"] == "gather" for turn in expected["history"])
    assert expected["history"]
    assert len(local_inputs) == len(expected["history"])
    action_schemas = {
        name: schema["properties"]["args"]
        for name, schema in canonical_schema.items()
        if name not in {"observe", "describe_tool"}
    }
    for _, tools in local_inputs:
        assert {tool["name"]: tool["parameters"] for tool in tools} == action_schemas

    instructions = "Verify a grasp receipt before advancing the relay."
    skill = tmp_path / "relay-skill" / "SKILL.md"
    skill.parent.mkdir()
    skill_text = "# Relay handover\n\nPlace at the relay point before changing arms.\n"
    skill.write_text(skill_text, encoding="utf-8")
    received = []

    async def play_trace(messages, info):
        step = len(received)
        assert {
            tool.name: tool.parameters_json_schema for tool in info.function_tools if tool.name != "read_image"
        } == canonical_schema
        if not step:
            user_parts = [
                part
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart)
            ]
            assert any(instructions in part.content and skill_text.strip() in part.content for part in user_parts)
            received.append("observe")
            yield {0: DeltaToolCall(name="observe", json_args="{}")}
            return

        returns = [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        tool_return = returns[-1]
        metadata = json.loads(tool_return.content[0])
        images = [part for part in tool_return.content if isinstance(part, BinaryContent)]
        index = step - 1
        if index:
            assert _stable_receipt(metadata["receipt"]) == _stable_receipt(expected["history"][index - 1]["receipt"])
        if index < len(expected["history"]):
            observation, _ = local_inputs[index]
            _assert_observation(metadata["observation"], images, observation)
            action = deepcopy(expected["history"][index]["call"])
            name = action.pop("tool")
            received.append(name)
            yield {0: DeltaToolCall(name=name, json_args=json.dumps(action))}
        else:
            _assert_observation(metadata["observation"], images, terminal_observation)
            received.append("finish")
            finish = {"status": "success", "summary": "Relay sequence completed."}
            yield {0: DeltaToolCall(name="finish", json_args=json.dumps(finish))}

    config_path = tmp_path / "relay.json"
    config_path.write_text(json.dumps(relay_config), encoding="utf-8")
    output = tmp_path / "rpent"
    summary = HarnessWrapper().run(
        {
            "rigo_config": str(config_path),
            "method": {"kind": "rpent"},
            "agent": {"max_turns": 64, "instructions": instructions},
            "tools": {**relay_config["tools"], "libraries": [str(skill.parent)]},
            "partition": "development",
            "case_ids": [case["id"]],
            "smoke": True,
        },
        output=output,
        model=FunctionModel(stream_function=play_trace),
    )

    assert summary["complete"], summary["method_cases"]
    method = json.loads((output / "method.json").read_text(encoding="utf-8"))
    assert method["tool_libraries"] == [{"name": "SKILL.md", "sha256": sha256(skill.read_bytes()).hexdigest()}]
    episode = output / "episodes" / "00000"
    assert received == ["observe", *[turn["call"]["tool"] for turn in expected["history"]], "finish"]
    with gzip.open(episode / "trace.json.gz", "rt", encoding="utf-8") as stream:
        replay_history = json.load(stream)
    assert [turn["call"] for turn in replay_history] == [turn["call"] for turn in expected["history"]]
    assert [_stable_receipt(turn["receipt"]) for turn in replay_history] == [
        _stable_receipt(turn["receipt"]) for turn in expected["history"]
    ]
    replay = json.loads((episode / "result.json").read_text(encoding="utf-8"))
    for key in ("case_id", "case_identity_sha256", "tool_profile_sha256", "controls", "score"):
        assert replay[key] == expected[key]
    assert replay["status"] == "completed"
    assert replay["score"]["success"] is True


@pytest.mark.rpent
def test_rpent_uses_one_model_loop_across_cases(tmp_path, relay_config):
    pytest.importorskip("rpent.planner.api_loop")
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from rpent.utils.logging import get_output_dir

    from alpha_agent.harness import HarnessWrapper

    def configured_output():
        try:
            return get_output_dir()
        except AssertionError:
            return None

    previous_output = configured_output()
    loops = []

    async def finish_simulator(_messages, info):
        loops.append(get_running_loop())
        tools = {tool.name for tool in info.function_tools}
        assert "ee_move" in tools
        assert "grasp" not in tools
        finish = {"status": "success", "summary": "Stopped at the initial pose."}
        yield {0: DeltaToolCall(name="finish", json_args=json.dumps(finish))}

    (tmp_path / "relay.json").write_text(json.dumps(relay_config), encoding="utf-8")
    (tmp_path / "agent.json").write_text('{"max_turns": 2}', encoding="utf-8")
    (tmp_path / "tools.json").write_text('{"profile": "motion"}', encoding="utf-8")
    spec = tmp_path / "harness.json"
    spec.write_text(
        json.dumps(
            {
                "rigo_config": "relay.json",
                "method": {"kind": "rpent"},
                "agent": "agent.json",
                "tools": "tools.json",
                "smoke": True,
                "case_ids": [case["id"] for case in cases_for("alphagym", "development", smoke=True)[:2]],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "run"
    summary = HarnessWrapper().run(spec, output=output, model=FunctionModel(stream_function=finish_simulator))
    assert summary["complete"], summary["method_cases"]
    assert summary["native_success"] == {"count": 2, "rate": 0.0}
    assert [case["finish"]["status"] for case in summary["method_cases"]] == ["success", "success"]
    assert len(loops) == 2 and loops[0] is loops[1] and loops[0].is_closed()
    assert configured_output() == previous_output


@pytest.mark.gpu
def test_a_trained_local_checkpoint_reads_the_canonical_relay_tools(tmp_path, relay_config):
    source = os.getenv("RIGO_ALPHAGYM_TRAINED_MODEL")
    checkpoint = os.getenv("RIGO_ALPHAGYM_TRAINED_CHECKPOINT")
    if not (source and checkpoint):
        pytest.skip("Set RIGO_ALPHAGYM_TRAINED_MODEL and RIGO_ALPHAGYM_TRAINED_CHECKPOINT for the model smoke test")
    from alpha_agent.rigo.drivers.vlm.checkpoint import load_policy
    from alpha_agent.rigo.recording.sample_store import TraceStore

    case = RELAY_CASES[0]
    config = {**relay_config, "runtime": {**relay_config["runtime"], "max_calls": 1}}
    with hosted_episode(config, case, tmp_path / "episode", driver="local_checkpoint") as episode:
        initial = episode.session.context()
        actor = load_policy(
            {
                "source": source,
                "device": "cpu",
                "dtype": "float32",
                "local_files_only": True,
                "max_pixels": 4096,
                "camera_limit": 1,
                "max_response_tokens": 64,
            },
            checkpoint,
            store=TraceStore(tmp_path / "samples"),
        )
        episode.save(run_driver(episode.session, ActorDriver(actor), seed=case["seed"]))

    assert len(actor.samples) == 1
    sample = actor.samples[0]
    assert sample["policy"]["checkpoint"] == sha256((Path(checkpoint) / "checkpoint.json").read_bytes()).hexdigest()
    assert sample["tools"] == initial["tools"]
    assert sample["images"][0]["observation_id"] == initial["observation"]["id"]
    assert sample["images"][0]["camera"] in initial["observation"]["cameras"]
    assert sample["sampled_logprobs"] and len(sample["sampled_logprobs"]) == len(sample["response_tokens"])
