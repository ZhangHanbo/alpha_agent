"""Run the same native LIBERO action sequence through Python and MCP stdio."""

import argparse
import asyncio
from itertools import count
from pathlib import Path
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from alpha_agent.rigo.app.runs import build_manifest
from alpha_agent.rigo.app.episodes import hosted_episode
from alpha_agent.rigo.app.config import load_config
from alpha_agent.rigo.eval import summarize_evaluations
from alpha_agent.rigo.eval.catalog import select_cases
from alpha_agent.rigo.eval.libero_smoke import OBJECT_SMOKE_CASE, OBJECT_SMOKE_IMAGE_SIZE, object_smoke_actions
from alpha_agent.rigo.app.evaluation import episode_provenance, freeze_evaluation
from alpha_agent.rigo.recording import finish_run, read_trace, start_run, validate_bundle
from alpha_agent.rigo.recording.artifacts import read_json, write_new_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "alpha_agent/rigo/configs/libero_smoke.json"


def _episode(root):
    return root / "episodes/00000"


def _configured_actions(config):
    for action in read_json(config)["policy"]["actions"]:
        # The MCP harness sends receipts back to both fixed and adaptive action generators.
        _ = yield action


async def _mcp(config, output, case, actions):
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "alpha_agent.cli",
            "rigo",
            "serve-mcp",
            "--config",
            str(config),
            "--output",
            str(output),
            "--case-id",
            case,
            "--record",
            "turns",
        ],
        cwd=str(ROOT),
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        assert (output / "evaluation-plan.json").is_file()
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        assert {"observe", "describe_tool", "ee_move", "finish"} <= tools.keys()
        assert "intent" in tools["ee_move"].inputSchema["properties"]
        snapshot = await session.call_tool("observe", {})
        assert any(item.type == "image" for item in snapshot.content)
        current = snapshot.structuredContent
        assert "score" not in current and "faults" not in current
        for ordinal in count():
            try:
                action = actions.send(current.get("receipt"))
            except StopIteration:
                break
            if current["episode_finished"]:
                break
            arguments = {key: value for key, value in action.items() if key != "tool"}
            if arguments.get("proposal_id") == "$last":
                arguments["proposal_id"] = current["receipt"]["proposal"]["proposal_id"]
            arguments.update(request_id=f"step-{ordinal}", observation_id=current["observation"]["id"])
            current = (await session.call_tool(action["tool"], arguments)).structuredContent
            assert "score" not in current and "faults" not in current
        closed = await session.call_tool("finish", {})
        assert closed.structuredContent["episode_finished"]
        assert (_episode(output) / "result.json").is_file()


def _signature(turn):
    receipt = turn["receipt"]
    return {
        "call": turn["call"],
        "status": receipt["status"],
        "reason": receipt.get("reason"),
        "verdicts": receipt["verdicts"],
        "controls": receipt["execution"]["controls"],
        "verification": receipt["verification"],
        "execution": {key: value for key, value in receipt["execution"].items() if key != "duration_s"},
        "observation_id": receipt["observation_id"],
    }


def _parity(python, mcp, *, expected_success):
    for root in (python, mcp):
        validation = validate_bundle(_episode(root))
        assert validation["valid"] and validation["complete"], validation
    left_plan, right_plan = map(read_json, (python / "evaluation-plan.json", mcp / "evaluation-plan.json"))
    assert left_plan["comparison_input_sha256"] == right_plan["comparison_input_sha256"]
    left_manifest, right_manifest = map(read_json, (python / "protocol.json", mcp / "protocol.json"))
    assert left_manifest["comparison_sha256"] == right_manifest["comparison_sha256"]
    case_id = left_manifest["ordered_cases"][0]["id"]
    for key in ("realized_reset_sha256", "runtime_identity_sha256", "tool_profile_sha256"):
        assert left_manifest["profiles"][case_id][key] is not None
        assert left_manifest["profiles"][case_id][key] == right_manifest["profiles"][case_id][key]
    left, right = map(read_json, (_episode(python) / "result.json", _episode(mcp) / "result.json"))
    assert left["status"] == right["status"] == "completed"
    assert left["score"] == right["score"]
    assert left["score"]["success"] is expected_success
    assert left["controls"] == right["controls"] == left["score"]["control_steps"]
    turns = [_signature(turn) for turn in read_trace(_episode(python))]
    assert turns == [_signature(turn) for turn in read_trace(_episode(mcp))]
    return left, turns


def _object_config(config):
    simulator = {**config["simulator"], "image_size": OBJECT_SMOKE_IMAGE_SIZE}
    for key in ("source_root", "runtime_python", "config_root"):
        if key in simulator:
            simulator[key] = str(ROOT / Path(simulator[key]).expanduser())
    return {
        "backend": "libero",
        "simulator": simulator,
        "cases": [OBJECT_SMOKE_CASE],
        "recording": "turns",
        "tools": {"profile": "perception", "disable_providers": ["sam3"]},
        "runtime": {
            "mode": "bounded_auto",
            "ceiling": "bounded_auto",
            "max_calls": 16,
            "max_controls": 280,
            "max_controls_per_call": 75,
            "safety": {
                "workspace": {"frame": "world", "lower_m": [-0.75, -0.75, -0.12], "upper_m": [0.75, 0.75, 0.75]}
            },
        },
        "policy": {"kind": "scripted", "scenario": "libero_object_public_pixels_v1"},
    }


def _python_object(config, output):
    (case,) = select_cases(config, "development")
    output.mkdir(parents=True)
    freeze_evaluation(output, config, [case], partition="development", client="python")
    run = start_run(
        output, config, argv=sys.argv, dependencies={"libero": config["simulator"]["source_root"]}, client="python"
    )
    try:
        with hosted_episode(config, case, _episode(output), driver="scripted") as episode:
            session = episode.session
            profiles = {case["id"]: episode_provenance(episode)}
            protocol = build_manifest(config, [case], episode.adapter.identity, profiles, "python")
            write_new_json(output / "protocol.json", protocol)
            actions, receipt = object_smoke_actions(), None
            for ordinal in count():
                try:
                    action = actions.send(receipt)
                except StopIteration:
                    break
                if session.finished:
                    break
                receipt = session.dispatch(
                    {**action, "request_id": f"step-{ordinal}", "observation_id": session.observation["id"]}
                )
            result = episode.finish("script_finished")
    finally:
        finish_run(output, run)
    write_new_json(output / "summary.json", summarize_evaluations([result["evaluator_annex"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    resolved = load_config(args.config, local=args.local).to_dict()
    output.mkdir(parents=True)
    config = output / "config.json"
    write_new_json(config, resolved)
    python, mcp = output / "python", output / "mcp"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "alpha_agent.cli",
            "rigo",
            "eval",
            "--config",
            str(config),
            "--output",
            str(python),
            "--record",
            "turns",
        ],
        cwd=ROOT,
        check=True,
    )
    protocol = read_json(python / "protocol.json")
    asyncio.run(_mcp(config, mcp, protocol["ordered_cases"][0]["id"], _configured_actions(config)))
    left, turns = _parity(python, mcp, expected_success=False)
    assert [turn["status"] for turn in turns] == ["rejected", "ok", "ok"]
    assert [turn["controls"] == 0 for turn in turns] == [True, True, False]
    print(f"LIBERO-Spatial safety and transport parity passed with {left['controls']} native controls.")

    object_run = output / "object"
    object_run.mkdir()
    object_config = _object_config(read_json(config))
    object_config_path = object_run / "config.json"
    write_new_json(object_config_path, object_config)
    python, mcp = object_run / "python", object_run / "mcp"
    _python_object(object_config, python)
    asyncio.run(_mcp(object_config_path, mcp, OBJECT_SMOKE_CASE["id"], object_smoke_actions()))
    result, turns = _parity(python, mcp, expected_success=True)
    assert all(turn["status"] == "ok" for turn in turns)
    print(f"LIBERO-Object native success matched across Python and MCP with {result['controls']} controls.")


if __name__ == "__main__":
    main()
