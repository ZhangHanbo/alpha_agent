import json

import numpy as np
import pytest

from alpha_agent.agent.cli import _manifest
from alpha_agent.agent.loop import run_episode
from alpha_agent.agent.protocol import cases_for
from alpha_agent.agent.report import report, write_new_json
from alpha_agent.agent.tools import Dispatcher, resolve
from alpha_agent.cli import main


class Adapter:
    capabilities = {"ee_move", "grasp"}

    def __init__(self):
        self.steps = 0
        self.commands = []

    def reset(self, case):
        self.steps = 0
        return self.observe()

    def observe(self):
        return {
            "instruction": "pick up the block",
            "proprio": [self.steps],
            "debug": {"secret_target": 1},
            "cameras": {
                "front": {
                    "rgb": np.zeros((3, 3, 3), np.uint8),
                    "depth": np.full((3, 3), 2.0),
                    "intrinsics": np.eye(3),
                    "camera_to_world": np.eye(4),
                    "frame": "base",
                    "ground_truth_labels": ["secret"],
                },
            },
        }

    def execute(self, name, args, *, max_controls):
        self.commands.append((name, args, max_controls))
        self.steps += 1
        return {"status": "failed", "controls": 1, "reason": "miss", "debug": "secret"}

    def score(self):
        return {"success": False, "terminated": False, "truncated": False}


def call(request_id, name, **args):
    return {"id": request_id, "tool": name, "args": args}


def test_tool_profile_and_provider_ablation():
    native = Adapter.capabilities | {"turn_head"}
    config = {"profile": "manipulation", "providers": {"sam3": {"revision": "pinned"}}, "dependencies": {"grasp": ["sam3"]}}
    available = resolve(config, native)
    names = {tool.name for tool in available.tools}
    assert {"segment", "grasp", "turn_head"} <= names
    masked = resolve({**config, "exclude": ["segment"]}, native)
    assert {"grasp", "turn_head"} <= {tool.name for tool in masked.tools}
    disabled = resolve({**config, "disable_providers": ["sam3"]}, native)
    assert not {"segment", "grasp"} & {tool.name for tool in disabled.tools}
    assert available.digest != masked.digest != disabled.digest
    with pytest.raises(ValueError, match="unavailable"):
        resolve({"include": ["turn_head"]}, Adapter.capabilities)


def test_rejected_duplicate_and_stale_calls_do_not_step():
    adapter = Adapter()
    dispatcher = Dispatcher(adapter, max_controls=4, max_controls_per_call=2)
    observation = dispatcher.reset({})
    assert "debug" not in observation
    assert "ground_truth_labels" not in observation["cameras"]["front"]
    assert dispatcher.dispatch(call("a", "base_move"))["reason"] == "tool_unavailable"
    grounded = dispatcher.dispatch(call("b", "project_target", camera="front", pixel=[1.0, 2.0]))
    assert grounded["evidence"]["position"] == [2.0, 4.0, 2.0]
    target = grounded["evidence"]["target"]
    grasp = call("c", "grasp", arm="arm", target=target)
    attempt = dispatcher.dispatch(grasp)
    assert attempt == {"status": "failed", "reason": "miss", "controls": 1, "observation_id": "obs-1"}
    assert dispatcher.observation["id"] == "obs-1"
    assert dispatcher.dispatch(grasp) == attempt
    assert dispatcher.dispatch(call("c", "grasp", arm="left", target=target))["reason"] == "request_id_conflict"
    assert dispatcher.dispatch(call("d", "grasp", arm="arm", target=target))["reason"] == "stale_or_unknown_target"
    assert dispatcher.dispatch(call("e", "ee_move", arm="arm", position=[0, 0, float("nan")]))["status"] == "rejected"
    assert adapter.steps == 1
    assert adapter.commands[0][1]["target"]["frame"] == "base"
    assert adapter.commands[0][2] == 2


def test_mask_grounding_uses_camera_depth():
    adapter = Adapter()
    profile = {"providers": {"sam3": {"revision": "pinned"}}}

    def model(rgb, prompt):
        assert prompt == "block"
        return [{"mask": np.eye(3, dtype=bool), "score": 0.5, "box": [0, 0, 3, 3]}]

    dispatcher = Dispatcher(adapter, profile, max_controls=3, segmenter=model)
    dispatcher.reset({})
    result = dispatcher.dispatch(call("a", "segment", camera="front", prompt="block"))
    mask = result["evidence"]["detections"][0]["mask_id"]
    grounded = dispatcher.dispatch(call("b", "project_target", camera="front", mask_id=mask))
    assert grounded["evidence"]["pixel"] == [1, 1]
    assert grounded["evidence"]["position"] == [2, 2, 2]


def test_loop_hides_score_and_preserves_sampled_stop():
    adapter = Adapter()
    case = {"id": "a"}

    def policy(obs, tools, history):
        assert "score" not in obs
        if not history:
            return "unparseable", {"tokens": [1]}
        return None, {"tokens": [2]}

    result = run_episode(adapter, case, policy)
    assert result["reason"] == "policy_stop"
    assert result["history"][0]["receipt"]["status"] == "rejected"
    assert result["history"][1]["sample"] == {"tokens": [2]}
    assert result["controls"] == 0


def test_full_protocol_populations_and_cli(tmp_path, capsys):
    all_cases = {split: cases_for("alphagym", split) for split in ("train", "development", "final")}
    assert [len(value) for value in all_cases.values()] == [512, 64, 128]
    assert len({case["id"] for value in all_cases.values() for case in value}) == 704
    primary = cases_for("robocasa", "pretrain")
    transfer = cases_for("robocasa", "target")
    assert len(primary) == len(transfer) == 2500
    assert {case["seed"] for case in primary}.isdisjoint({case["seed"] for case in transfer})
    behavior = cases_for("behavior", "final")
    assert len(behavior) == 1000
    assert len({case["task_id"] for case in behavior}) == 100
    assert {case["instance"] for case in behavior} == set(range(10))
    config = tmp_path / "config.json"
    write_new_json(config, {"suite": "behavior"})
    assert main(["agent", "validate", "--config", str(config), "--split", "final"]) == 0
    assert len(json.loads(capsys.readouterr().out)["cases"]) == 1000


def _evidence(tmp_path, name, results):
    root = tmp_path / name
    root.mkdir()
    protocol = _manifest({"suite": "alphagym"}, "development", True)
    write_new_json(root / "protocol.json", protocol)
    for index, success in enumerate(results):
        if success is None:
            continue
        folder = root / "episodes" / f"{index:05d}"
        folder.mkdir(parents=True)
        case = protocol["cases"][index]
        result = {
            "case_id": case["id"], "status": "completed",
            "score": {"success": success, "forced_miss": case["condition"] == "forced_miss"},
        }
        write_new_json(folder / "result.json", result)
    return root


def test_report_preserves_missing_and_pairs_by_case(tmp_path):
    left = _evidence(tmp_path, "left", [True, False, None, True])
    right = _evidence(tmp_path, "right", [True, True, False, False])
    result = report(left, right)
    assert result["status"] == result["paired"]["status"] == "incomplete"
    assert result["completed"] == 3
    assert result["recovery_success"] == .5
    assert result["forced_misses_injected"] == 2
    assert result["paired"]["success"]["difference"] == .25
    protocol_path = left / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["budgets"]["max_calls"] = 1
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="checksum"):
        report(left)


def test_campaign_records_preflight_failure(tmp_path, capsys):
    config = tmp_path / "config.json"
    output = tmp_path / "run"
    write_new_json(config, {
        "suite": "alphagym", "simulator": {"runtime_python": str(tmp_path / "missing")},
        "policy": {"kind": "hold"},
    })
    exit_code = main(["agent", "eval", "--config", str(config), "--output", str(output), "--smoke"])
    assert exit_code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "incomplete"
    assert len(result["missing"]) == 4
    assert "Worker Python is missing" in result["preflight_error"]


def test_case_subsets_use_public_partitions():
    config = {"suite": "alphagym"}
    one = "relay-1005-left_to_right-nominal"
    selected = _manifest(config, "train", False, [one])
    assert selected["subset"] and [case["id"] for case in selected["cases"]] == [one]
    with pytest.raises(ValueError, match="unique case"):
        _manifest(config, "development", False, [one])
    with pytest.raises(ValueError, match="Explicit cases"):
        _manifest(config, "final", False, [one])


def test_demonstration_replay_requires_the_same_native_result():
    from alpha_agent.agent.loop import replay_demonstration

    class OneStep(Adapter):
        def score(self):
            return {"success": bool(self.steps), "terminated": bool(self.steps), "truncated": False}

    def policy(observation, tools, history):
        return call("move", "ee_move", arm="arm", position=[0, 0, .1])

    simulator = OneStep()
    case = {"id": "relay", "seed": 2}
    original = run_episode(simulator, case, policy)
    assert replay_demonstration(simulator, case, original)["verified"] is True
    assert replay_demonstration(simulator, case, {**original, "controls": 2})["verified"] is False
