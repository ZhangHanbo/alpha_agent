"""Exercise the episode artifact formats at the host and worker boundaries."""

import json
import subprocess
import sys

import numpy as np
import pytest

from alpha_agent.rigo.recording import (
    EpisodeBundle, WorkerRecorder, compare_replay, export_html, inspect_bundle, read_events, validate_bundle,
)


def _result():
    return {
        "status": "completed", "score": {"success": False},
        "history": [{
            "call": {"request_id": "call-1", "tool": "ee_move"},
            "receipt": {"status": "ok", "execution": {"controls": 1, "duration_s": 1.0}},
            "observation": {"cameras": {"main": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)}}},
        }],
        "evaluator_annex": {"faults": [{"kind": "grasp_miss"}]},
    }


def test_complete_bundle_is_durable_before_finish_and_checksums_detect_changes(tmp_path):
    root = tmp_path / "episode"
    bundle = EpisodeBundle(root, {"id": "demo", "faults": [{"kind": "grasp_miss"}]}, driver="mcp",
                           mode="bounded_auto", recording="turns")
    bundle.emit("session.started", {"case": {"id": "demo", "faults": [{"kind": "grasp_miss"}]}})
    bundle.emit("call.received", request_id="call-1")
    bundle.append_agent_record("local.jsonl", {"prompt": "stand by", "request_id": "call-1"})
    with pytest.raises(ValueError, match="evaluator channel"):
        bundle.emit("fault.injected")
    bundle.emit("fault.injected", {"kind": "grasp_miss"}, request_id="call-1", channel="evaluator")
    bundle.persist_result(_result())
    assert json.loads((root / "result.json").read_text())["score"]["success"] is False
    assert json.loads((root / "manifest.json").read_text())["complete"] is False
    bundle.emit("session.finished")
    bundle.finalize()
    assert bundle.finalize()["complete"] is True
    assert read_events(root)[0]["payload"] == {"case": {"id": "demo"}}
    assert read_events(root)[2]["payload"]["kind"] == "grasp_miss"
    assert json.loads((root / "agent" / "local.jsonl").read_text())["request_id"] == "call-1"
    assert validate_bundle(root) == {"valid": True, "complete": True, "errors": []}
    assert inspect_bundle(root)["turns"][0]["receipt"]["status"] == "ok"
    assert "Turn 1 ee_move" in export_html(root).read_text()
    (root / "result.json").write_text("{}")
    assert "Artifact checksum or size differs: result.json" in validate_bundle(root)["errors"]


def test_live_bundle_and_interrupted_event_remain_readable(tmp_path):
    directory = tmp_path / "episode"
    bundle = EpisodeBundle(directory, {"id": "c"}, driver="oracle", mode="bounded_auto", recording="off")
    bundle.emit("session.started")
    with (directory / "events.jsonl").open("a") as stream:
        stream.write('{"partial"')
    assert validate_bundle(directory) == {"valid": True, "complete": False, "errors": []}
    assert inspect_bundle(directory)["reason"] == "missing_episode_evidence"
    bundle.finalize(complete=False)


def test_killed_recording_process_leaves_readable_manifest(tmp_path):
    program = """
import sys
from alpha_agent.rigo.recording import EpisodeBundle
bundle = EpisodeBundle(sys.argv[1], {"id": "crash"}, driver="script", mode="bounded_auto", recording="turns")
bundle.emit("session.started")
print("ready", flush=True)
sys.stdin.read()
"""
    root = tmp_path / "crashed"
    with subprocess.Popen([sys.executable, "-c", program, str(root)], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        try:
            assert process.stdout.readline().strip() == "ready"
        finally:
            process.kill()
            process.wait(timeout=5)
    assert read_events(root)[0]["kind"] == "session.started"
    assert validate_bundle(root) == {"valid": True, "complete": False, "errors": []}


def test_full_recorder_synchronizes_cameras_and_robot_state(tmp_path):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    directory = tmp_path / "episode"
    bundle = EpisodeBundle(directory, {"id": "video"}, driver="oracle", mode="bounded_auto", recording="full")
    bundle.emit("session.started")
    recorder = WorkerRecorder(bundle.record_worker_config())
    render_count = 0

    def render():
        nonlocal render_count
        render_count += 1
        image = np.full((16, 16, 3), render_count, dtype=np.uint8)
        return {"overhead": {"rgb": image}, "wrist": image}

    for tick in range(9):
        recorder.capture(sim_step=tick, sim_time_s=tick * 0.025, cameras=render, robot={"left": {"qpos": [tick]}},
                         objects={"block": {"xyz": [1, 2, 3]}}, request_id="call-1" if tick else None)
    recorder.close()
    assert render_count == 3
    bundle.emit("call.received", request_id="call-1")
    bundle.emit("execution.ended", request_id="call-1", sim_step=8, sim_time_s=0.2)
    bundle.emit("session.finished")
    bundle.finalize(_result())
    video = json.loads((directory / "video" / "index.json").read_text())
    assert [frame["sim_step"] for frame in video["cameras"]["overhead"]] == [0, 4, 8]
    assert video["cameras"]["overhead"] == video["cameras"]["wrist"]
    for camera in ("overhead", "wrist"):
        frames = ffmpeg.read_frames(str(directory / "video" / f"{camera}.mp4"))
        next(frames)
        assert len(list(frames)) == 3
    with np.load(directory / "state" / "robot.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["sim_step"], np.arange(9))
        np.testing.assert_array_equal(data["state/left/qpos"][:, 0], np.arange(9))
    assert validate_bundle(directory) == {"valid": True, "complete": True, "errors": []}
    assert "data:video/mp4;base64," in export_html(directory).read_text()


def test_legacy_missing_native_evidence_and_replay_receipt_comparison(tmp_path):
    assert inspect_bundle(tmp_path)["version"] == "legacy"
    assert inspect_bundle(tmp_path)["reason"] == "missing_episode_evidence"
    lead = _result()["history"]
    replay = _result()["history"]
    replay[0]["receipt"]["execution"]["duration_s"] = 10.0
    assert compare_replay(lead, replay)["deterministic"]
    replay[0]["receipt"]["execution"]["controls"] += 1
    assert compare_replay(lead, replay)["first_different_turn"] == 0
