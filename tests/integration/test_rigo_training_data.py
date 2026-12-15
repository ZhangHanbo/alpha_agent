"""Exercise deterministic preparation, admission, and compatible lazy data access."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_agent.rigo.contracts import CONTRACT_VERSION
from alpha_agent.rigo.eval import fault_schedule_digest
from alpha_agent.rigo.learn import dataset, prepare
from alpha_agent.rigo.learn.demonstrations import export_demonstration, replay_success
from alpha_agent.rigo.recording import EpisodeBundle


CASE = {"id": "train-reset-1", "split": "train", "partition": "train", "seed": 5}
SIMULATOR = {"commit": "a" * 40, "asset_sha256": "1" * 64}
PROVENANCE = {
    "contract": CONTRACT_VERSION, "tool_profile_sha256": "2" * 64,
    "case_identity_sha256": "3" * 64, "prompt_sha256": "4" * 64,
}


def _history(call_args=None):
    return [{
        "contract": CONTRACT_VERSION, "decision": "recover", "decision_source": "inferred",
        "observation": {
            "id": "obs-1", "instruction": "Sort the cubes", "proprio": [0.1],
            "rigo_context": {"state": "ready"},
            "cameras": {
                "wrist": {"rgb": np.arange(18, dtype=np.uint8).reshape(2, 3, 3), "frame": "wrist"},
                "overview": {"rgb": np.full((2, 2, 3), 111, dtype=np.uint8), "frame": "world"},
            },
        },
        "tools": [{"name": "grasp", "schema": {"type": "object"}}],
        "call": {"request_id": "call-1", "observation_id": "obs-1", "tool": "grasp", "phase": "commit",
                 "args": {"object": "cube"} if call_args is None else call_args},
        "receipt": {
            "contract": CONTRACT_VERSION, "request_id": "call-1", "status": "ok", "observation_id": "obs-2",
            "execution": {"controls": 4}, "verification": {"verdict": "met"},
        },
    }]


def _result(case=CASE, history=None, *, success=True):
    score = {"success": success, "terminated": success, "truncated": False}
    return {
        **PROVENANCE, "case_id": case["id"], "status": "completed", "reason": "native_boundary", "controls": 4,
        "score": score, "history": _history() if history is None else history,
        "evaluator_annex": {
            "case_id": case["id"], "native_score": score, "status": "completed",
            "fault_schedule_sha256": fault_schedule_digest(case),
            "turns": [{"request_id": "call-1", "decision": {"value": "recover"}, "privileged_state": "secret"}],
        },
    }


def _bundle(path, case=CASE, *, driver="oracle", level="turns", complete=True, mediated=False, result=None):
    result = _result(case) if result is None else result
    bundle = EpisodeBundle(path, case, driver=driver, mode="bounded_auto", recording=level,
                           provenance={**PROVENANCE, "simulator": SIMULATOR})
    bundle.emit("session.started")
    if mediated:
        bundle.emit("approval.resolved", {"resolution": "approval_granted"}, request_id="call-1")
    bundle.emit("call.received", request_id="call-1")
    bundle.emit("session.finished")
    bundle.finalize(result, complete=complete)
    return path


def _export(path):
    result = _result()
    row = export_demonstration(path, CASE["id"], result)
    return row, {**result, "demonstration_replay": {"verified": True}}


def test_prepare_bundle_preserves_exact_images_and_explicit_targets(tmp_path, monkeypatch):
    legacy_case = {key: value for key, value in CASE.items() if key != "partition"}
    result = _result(legacy_case)
    turn = result["history"][0]
    turn["thinking"] = "Check the grasp against the receipt."
    turn["sample"] = {"thinking": "opaque client reasoning to exclude"}
    turn["observation"]["ground_truth"] = "exclude observation truth"
    turn["observation"]["proprio"] = np.array([0.125, 0.375], dtype=np.float32)
    turn["observation"]["robot"] = {"joint_position": np.array([1.25], dtype=np.float32)}
    turn["receipt"]["private_state"] = "exclude receipt truth"
    source = _bundle(tmp_path / "episode", legacy_case, result=result)
    seen = []

    def verify(case, original, manifest):
        assert case == CASE
        assert manifest["provenance"]["simulator"] == SIMULATOR
        observed = original["history"][0]
        assert list(observed["observation"]["cameras"]) == ["wrist", "overview"]
        np.testing.assert_array_equal(observed["observation"]["cameras"]["wrist"]["rgb"],
                                      turn["observation"]["cameras"]["wrist"]["rgb"])
        assert "ground_truth" not in observed["observation"]
        assert "private_state" not in observed["receipt"]
        assert "sample" not in observed
        seen.append(case["id"])
        return True

    root = tmp_path / "prepared"
    manifest = prepare.prepare_data([source], root, train_cases=[CASE], replay_bundle=verify)
    alternate = prepare.prepare_data([source], tmp_path / "second", train_cases=[CASE], replay_bundle=verify)
    assert seen == [CASE["id"], CASE["id"]]
    assert manifest == alternate
    assert manifest["counts"] == {"admitted": 1, "rejected": 0, "turns": 1, "by_rejection": {}}
    assert manifest["index"][0]["tool_profile_sha256"] == PROVENANCE["tool_profile_sha256"]
    assert manifest["index"][0]["source"]["sha256"] == sha256((source / "manifest.json").read_bytes()).hexdigest()

    load_row = dataset.read_demonstration_row
    with monkeypatch.context() as lazy:
        lazy.setattr(dataset, "read_demonstration_row", lambda *_: pytest.fail("prepared rows must be lazy"))
        episodes, digest, store = dataset.read_demonstrations(root)
        assert len(episodes) == 1 and episodes.turn_counts == (1,)
        assert digest == manifest["dataset_sha256"]
    assert dataset.read_demonstration_row is load_row
    row, = episodes[0]
    assert row["thinking"] == turn["thinking"]
    assert row["observation"]["proprio"] == [0.125, 0.375]
    assert row["observation"]["robot"]["joint_position"] == [1.25]
    assert json.loads(row["response"]) == {"tool": "grasp", "args": {"object": "cube"}, "phase": "commit"}
    cameras = row["observation"]["cameras"]
    assert [camera["name"] for camera in cameras] == ["wrist", "overview"]
    np.testing.assert_array_equal(store.read_image(cameras[0]["rgb"]), turn["observation"]["cameras"]["wrist"]["rgb"])

    (root / cameras[0]["rgb"]).write_bytes(b"mutated")
    with pytest.raises(ValueError, match="checksum"):
        dataset.read_demonstrations(root)


def test_preparation_rejects_sources_without_admissible_evidence(tmp_path):
    paths = [
        _bundle(tmp_path / "bad-split", {**CASE, "partition": "test_id"}),
        _bundle(tmp_path / "bad-reset", {**CASE, "seed": 99}),
        _bundle(tmp_path / "stopped", complete=False),
        _bundle(tmp_path / "external", driver="codex"),
        _bundle(tmp_path / "mediated", mediated=True),
        _bundle(tmp_path / "off", level="off"),
        _bundle(tmp_path / "failed-native", result=_result(success=False)),
        _bundle(tmp_path / "bad-checksum"),
        _bundle(tmp_path / "replay-mismatch"),
    ]
    (paths[-2] / "arrays.npz").write_bytes(b"corrupt")
    prepared = tmp_path / "prepared"
    calls = []

    def reject(*args):
        calls.append(args[0]["id"])
        return False

    manifest = prepare.prepare_data(paths, prepared, train_cases=[CASE], replay_bundle=reject)
    assert calls == [CASE["id"]]
    assert manifest["counts"]["admitted"] == 0
    assert manifest["counts"]["by_rejection"] == {
        "case_identity_mismatch": 1, "held_out_case": 1, "incomplete_bundle": 1,
        "invalid_bundle_checksum_or_format": 1, "mediated_bundle": 1, "missing_turn_images": 1,
        "native_replay_mismatch": 1, "native_success_not_verified": 1, "unsupported_demonstrator": 1,
    }
    with pytest.raises(ValueError, match="No verified demonstrations"):
        dataset.read_demonstrations(prepared)


def test_verified_collection_export_and_legacy_digest(tmp_path):
    source = tmp_path / "run"
    original, replayed = _export(source / "dataset")
    legacy, before, _ = dataset.read_demonstrations(source / "dataset")
    assert legacy.turn_counts == (1,)
    assert before == sha256(original.read_bytes()).hexdigest()
    rejected = prepare.prepare_data([source], tmp_path / "unverified", train_cases=[CASE])
    assert rejected["counts"]["by_rejection"] == {"missing_replay_admission": 1}

    sidecar = prepare.write_replay_admission(source / "dataset", CASE, replayed, original, simulator=SIMULATOR)
    prepared = tmp_path / "prepared"
    manifest = prepare.prepare_data([source], prepared, train_cases=[CASE])
    assert manifest["index"][0]["source"]["admission"]["sha256"] == sha256(sidecar.read_bytes()).hexdigest()
    episodes, digest, _ = dataset.read_demonstrations(prepared)
    assert digest == manifest["dataset_sha256"]
    assert legacy[0] == episodes[0]

    (source / "dataset" / Path(legacy[0][0]["observation"]["cameras"][0]["rgb"])).write_bytes(b"modified")
    rejected = prepare.prepare_data([source], tmp_path / "altered", train_cases=[CASE])
    assert rejected["counts"]["by_rejection"] == {"export_image_checksum_mismatch": 1}
    original.write_bytes(original.read_bytes() + b"\n")
    rejected = prepare.prepare_data([source], tmp_path / "altered-row", train_cases=[CASE])
    assert rejected["counts"]["by_rejection"] == {"export_checksum_mismatch": 1}


def test_replay_success_rechecks_views_tools_and_native_outcome():
    expected = _result()
    replayed = deepcopy(expected)
    session = SimpleNamespace(dispatch=lambda _: None, finish=lambda _: replayed)
    assert replay_success(session, expected)
    replayed["history"][0]["observation"]["cameras"]["wrist"]["rgb"][0, 0, 0] ^= 1
    assert not replay_success(session, expected)
    replayed = deepcopy(expected)
    replayed["history"][0]["observation"]["cameras"] = dict(
        reversed(list(replayed["history"][0]["observation"]["cameras"].items()))
    )
    assert not replay_success(session, expected)
    replayed = deepcopy(expected)
    replayed["history"][0]["tools"][0]["schema"]["required"] = ["object"]
    assert not replay_success(session, expected)
    replayed = deepcopy(expected)
    replayed["controls"] += 1
    assert not replay_success(session, expected)
    replayed = deepcopy(expected)
    replayed["score"]["truncated"] = True
    assert not replay_success(session, expected)
