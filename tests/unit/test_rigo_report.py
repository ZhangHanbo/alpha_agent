import pytest

from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.eval.reports import report
from alpha_agent.rigo.core.digest import fingerprint


def _run(tmp_path, name, *, manifest_changes=None, runtime_changes=None, tools=None, results=True):
    root = tmp_path / name
    root.mkdir()
    manifest = {
        "suite": "alphagym",
        "benchmark_revision": "simulator-revision",
        "simulator": {
            "source_root": f"/{name}/alpha_gym",
            "runtime_python": f"/{name}/venv/bin/python",
            "env": {"MUJOCO_GL": "egl"},
            "low_level_contact": True,
        },
        "asset_identity": {"scene": "pinned-scene"},
        "safety": {"profile": "simulation"},
        "budgets": {"max_calls": 64, "max_controls": 1600, "max_controls_per_call": 400},
        "evaluation": {"allocated_gpus": 1 if name == "cloud" else 0},
        "policy": {"provider": name},
        "cases": [
            {"id": "nominal", "task_id": "relay", "group": "nominal", "condition": "nominal"},
            {"id": "miss", "task_id": "relay", "group": "forced_miss", "condition": "forced_miss"},
            {"id": "miss-not-injected", "task_id": "relay", "group": "forced_miss", "condition": "forced_miss"},
        ],
        **(manifest_changes or {}),
    }
    write_new_json(root / "protocol.json", {**manifest, "protocol_sha256": fingerprint(manifest)})
    runtime = {
        "simulator": {"commit": "simulator-revision", "source_root": f"/{name}/alpha_gym"},
        "pybullet": "3.2.7",
        **(runtime_changes or {}),
    }
    write_new_json(root / "runtime.json", runtime)
    digest = fingerprint(tools or ["observe", "ee_move"])
    write_new_json(root / "resolved_tools.json", {"relay": {"sha256": digest}})
    if results:
        for index, case in enumerate(manifest["cases"]):
            folder = root / "episodes" / f"{index:05d}"
            folder.mkdir(parents=True)
            write_new_json(folder / "result.json", {
                "case_id": case["id"], "status": "completed", "tool_profile_sha256": digest,
                "score": {"success": case["id"] != "miss-not-injected", "forced_miss": case["id"] == "miss"},
                "rejected_calls": index,
                "interrupted_calls": int(case["id"] == "miss"),
                "attempt_elapsed_s": 1,
            })
    return root


def test_strict_report_pairs_same_inputs_across_hosts(tmp_path):
    local = _run(tmp_path, "local")
    cloud = _run(tmp_path, "cloud")
    local_manifest = read_json(local / "protocol.json")
    assert local_manifest["protocol_sha256"] != read_json(cloud / "protocol.json")["protocol_sha256"]
    result = report(local, cloud, strict=True)
    assert result["comparison_sha256"] == report(cloud, strict=True)["comparison_sha256"]
    assert result["paired"]["success"]["difference"] == 0
    assert result["forced_cases_completed"] == 2
    assert result["forced_misses_injected"] == result["recovery_successes"] == 1
    assert result["recovery_success"] == 1
    assert result["rejected_calls"] == 3
    assert result["interrupted_calls"] == 1
    assert read_json(local / "protocol.json") == local_manifest
    assert read_json(local / "runtime.json")["simulator"]["source_root"] == "/local/alpha_gym"


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"manifest_changes": {"benchmark_revision": "another-revision"}}, "benchmark_revision"),
        ({"manifest_changes": {"asset_identity": {"scene": "another-scene"}}}, "asset_identity"),
        ({"manifest_changes": {"safety": {"profile": "another-profile"}}}, "safety"),
        ({"manifest_changes": {"budgets": {"max_calls": 65}}}, "budgets"),
        ({"manifest_changes": {"evaluation": {"native": False}}}, "native_evaluation"),
        ({"runtime_changes": {"pybullet": "3.2.6"}}, "runtime_identity"),
        ({"tools": ["observe"]}, "tool_profile_digests"),
    ],
)
def test_strict_comparison_rejects_mismatched_inputs(tmp_path, changes, field):
    left = _run(tmp_path, "local")
    right = _run(tmp_path, "cloud", **changes)
    with pytest.raises(ValueError, match=field):
        report(left, right, strict=True)


def test_strict_comparison_checks_case_order_and_simulator_behavior(tmp_path):
    left = _run(tmp_path, "local")
    manifest = read_json(left / "protocol.json")
    right = _run(tmp_path, "cloud", manifest_changes={
        "cases": list(reversed(manifest["cases"])),
        "simulator": {**manifest["simulator"], "low_level_contact": False},
    })
    with pytest.raises(ValueError, match="ordered_cases, simulator"):
        report(left, right, strict=True)


def test_legacy_report_keeps_tool_ablations_and_reports_missing_strict_provenance(tmp_path):
    left = _run(tmp_path, "local")
    right = _run(tmp_path, "cloud", tools=["observe"], manifest_changes={
        "simulator": read_json(left / "protocol.json")["simulator"],
    }, runtime_changes={
        "simulator": read_json(left / "runtime.json")["simulator"],
    })
    assert report(left, right)["paired"]["status"] == "completed"
    with pytest.raises(ValueError, match="tool_profile_digests"):
        report(left, right, strict=True)
    (right / "runtime.json").unlink()
    assert report(right, strict=True)["comparison_sha256"] is None
    with pytest.raises(ValueError, match="require runtime and resolved tool evidence"):
        report(left, right, strict=True)


def test_call_totals_remain_unknown_with_no_episode_evidence(tmp_path):
    root = _run(tmp_path, "local", results=False)
    summary = report(root, strict=True)
    assert summary["status"] == "incomplete"
    assert summary["recovery_success"] is None
    assert summary["rejected_calls"] is summary["interrupted_calls"] is None


def test_report_does_not_count_unscored_or_abandoned_results_as_successes(tmp_path):
    left, right = _run(tmp_path, "left"), _run(tmp_path, "right")
    changes = [
        {"status": "infrastructure_error", "score": None},
        {"score": {"success": True, "scored": False}},
        {"score": {"success": True}, "reason": "operator_stop"},
    ]
    for index, change in enumerate(changes):
        path = left / "episodes" / f"{index:05d}" / "result.json"
        value = {**read_json(path), **change}
        path.unlink()
        write_new_json(path, value)
    summary = report(left, right, strict=True)
    assert summary["completed"] == 0
    assert summary["infrastructure_errors"] == ["nominal"]
    assert set(summary["invalid_records"]) == {"miss", "miss-not-injected"}
    assert summary["cost"]["allocated_gpu_s_per_success"] is None
    assert summary["paired"]["status"] == "incomplete"
    assert summary["paired"]["success"] is None
