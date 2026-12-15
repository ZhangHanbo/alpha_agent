from hashlib import sha256
import json
from pathlib import Path

import pytest

from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.app.config import parse_config
from alpha_agent.rigo.app.registry import backend_module
from alpha_agent.rigo.eval import catalog
from alpha_agent.rigo.eval.protocol import (
    backend_variant,
    check_qualification,
    reset_provenance,
)
from alpha_agent.rigo.drivers.vlm.checkpoint import policy_provenance, with_checkpoint
from alpha_agent.rigo.app.evaluation import compare_episode_identities, freeze_evaluation


@pytest.mark.parametrize(
    "backend,simulator",
    [
        ("libero", {"env_id": "dual_franka", "env_task": "block_transfer"}),
        ("alphagym", {"env_id": "dual_franka", "task": "relay"}),
        ("alphagym", {"env_task": "block_transfer"}),
        ("alphagym", {"task": "nonexistent"}),
    ],
)
def test_invalid_simulator_selector_fails_before_case_selection_or_execution(tmp_path, backend, simulator):
    config = {"backend": backend, "simulator": simulator}
    with pytest.raises(ValueError, match="AlphaGym|env_id"):
        parse_config(config, path=tmp_path / "config.json")
    for resolve in (backend_module, backend_variant, lambda config: catalog.select_cases(config, "development")):
        with pytest.raises(ValueError, match="AlphaGym|env_id"):
            resolve(config)


def test_catalog_and_launch_agree_on_available_methods_and_partitions():
    config = {"backend": "alphagym", "simulator": {"env_id": "dual_franka", "env_task": "block_transfer"}}
    assert not catalog.supports_oracle(config)
    assert catalog.supports_oracle({"backend": "alphagym", "simulator": {"task": "relay"}})
    assert not catalog.supports_oracle({"backend": "alphagym", "simulator": {"task": "open_tabletop"}})
    partitions = catalog.available_partitions({"backend": "robocasa"})
    assert {"pretrain", "target"} <= set(partitions) <= set(catalog.EVALUATION_PARTITIONS)


def test_unlabeled_cases_cannot_be_reclassified_as_training_or_holdout(tmp_path):
    case = {"id": "unlabeled", "seed": 7}
    config = {"backend": "alphagym", "cases": [case]}
    assert catalog.available_partitions(config) == ["development"]
    assert catalog.select_cases(config, "development") == [{**case, "partition": "development"}]
    for split in ("train", "final", "test_visual"):
        with pytest.raises(ValueError, match="No Rigo cases"):
            catalog.select_cases(config, split)
        with pytest.raises(ValueError, match="declared partition"):
            freeze_evaluation(tmp_path, config, [case], partition=split, client="python")


def test_smoke_applies_after_partition_selection_and_keeps_requested_ids():
    config = {
        "backend": "alphagym",
        "cases": [
            {"id": "training", "partition": "train"},
            {"id": "a"},
            {"id": "b"},
            {"id": "c"},
            {"id": "holdout", "partition": "final"},
        ],
    }
    assert [c["id"] for c in catalog.select_cases(config, "development", True)] == ["a"]
    assert [c["id"] for c in catalog.select_cases(config, "development", True, ["c", "b"])] == ["b", "c"]
    with pytest.raises(ValueError, match="Smoke populations"):
        catalog.select_cases(config, "final", True)
    assert len(catalog.select_cases({"backend": "alphagym"}, "development", True)) == 4


@pytest.mark.parametrize(
    ("backend", "partition", "native", "count"),
    [
        ("robocasa", "development", "pretrain", 3),
        ("robocasa", "final", "pretrain", 2500),
        ("behavior", "development", "public_test", 1000),
        ("behavior", "final", "public_test", 1000),
    ],
)
def test_transfer_catalog_preserves_native_split(backend, partition, native, count):
    cases = catalog.select_cases({"backend": backend}, partition)
    assert len(cases) == count
    assert {case["split"] for case in cases} == {native}
    assert {case["native_split"] for case in cases} == {native}
    assert {case["partition"] for case in cases} == {partition}
    chosen = catalog.select_cases({"backend": backend}, partition, selected=[cases[-1]["id"], cases[0]["id"]])
    assert chosen == [cases[0], cases[-1]]


def test_explicit_transfer_cases_disallow_ambiguous_native_split():
    case = {"id": "scene", "partition": "development", "native_split": "target"}
    config = {"backend": "robocasa", "cases": [case]}
    assert catalog.select_cases(config, "development") == [{**case, "split": "target"}]
    assert "split" not in case
    config["cases"] = [{**case, "split": "pretrain"}]
    with pytest.raises(ValueError, match="valid native split"):
        catalog.select_cases(config, "development")


def test_composition_partition_retains_catalog_order_and_native_test_names(monkeypatch):
    rows = (
        {"id": "validation_04", "split": "validation"},
        {"id": "visual_01", "split": "test_visual"},
        {"id": "id_02", "split": "test_id"},
    )
    monkeypatch.setattr(catalog, "composition_catalog", lambda *_: rows)
    config = {"backend": "alphagym", "simulator": {"task": "composition"}}
    cases = catalog.select_cases(config, "development", True)
    assert cases == [
        {"id": "validation_04", "split": "development", "partition": "development", "native_split": "validation"}
    ]
    cases = [catalog.select_cases(config, split)[0] for split in ("test_visual", "test_id")]
    assert [(case["id"], case["native_split"]) for case in cases] == [
        ("visual_01", "test_visual"),
        ("id_02", "test_id"),
    ]
    assert "final" not in catalog.available_partitions(config)
    with pytest.raises(ValueError, match="development-only"):
        catalog.select_cases(config, "final")


def test_native_composition_uses_disjoint_protocol_catalog(monkeypatch):
    def population(python, root, split):
        return tuple(
            dict(id=f"{split}-{i}", split=split, instance=i, protocol_id=catalog.COMPOSE_PROTOCOL) for i in range(3)
        )

    monkeypatch.setattr(catalog, "composition_catalog", population)
    config = {"backend": "alphagym", "simulator": {"env_id": "dual_franka", "env_task": "composition"}}
    assert catalog.available_partitions(config) == ["development", "final"]
    assert not catalog.supports_oracle(config)
    dev = catalog.select_cases(config, "development", smoke=True)
    assert [row["id"] for row in dev] == ["dev-0"]
    final = catalog.select_cases(config, "final")
    assert [row["id"] for row in final] == ["eval-0", "eval-1", "eval-2"]
    assert all(row["partition"] == "final" and row["native_split"] == "eval" for row in final)
    with pytest.raises(ValueError, match="full composition population"):
        catalog.select_cases(config, "final", selected=["eval-0"])
    with pytest.raises(ValueError, match="without fault"):
        catalog.select_cases({**config, "fault_matrix": True}, "final")
    with pytest.raises(ValueError, match="requires the catalog"):
        catalog.select_cases({**config, "cases": dev}, "final")
    with pytest.raises(ValueError, match="development or final"):
        catalog.select_cases(config, "train")


def test_legacy_franka_config_normalizes_before_selection():
    config = parse_config(
        {"backend": "alphagym", "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"}},
        path=Path("legacy.json"),
    ).execution_dict()
    assert config["simulator"]["env_id"] == "dual_franka"
    assert len(catalog.select_cases(config, "development", smoke=True)) == 2


def test_frozen_inputs_are_portable_and_separate_evaluation_treatment(tmp_path):
    left_dir, right_dir = tmp_path / "left", tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()
    config = {
        "backend": "libero",
        "recording": "turns",
        "simulator": {"source_root": "/local/libero", "image_size": 96},
        "runtime": {"max_calls": 4},
        "policy": {"kind": "scripted", "actions": []},
    }
    cases = catalog.select_cases(config, "development")
    left = freeze_evaluation(left_dir, config, cases, partition="development", client="python")
    right_config = {
        **config,
        "simulator": {**config["simulator"], "source_root": "/cloud/libero"},
        "policy": {"kind": "hold"},
    }
    right = freeze_evaluation(right_dir, right_config, cases, partition="development", client="mcp")
    assert left["comparison_input_sha256"] == right["comparison_input_sha256"]
    assert left["plan_sha256"] != right["plan_sha256"]
    assert left["plan_sha256"] == fingerprint({key: value for key, value in left.items() if key != "plan_sha256"})
    assert json.loads((left_dir / "evaluation-plan.json").read_text()) == left
    with pytest.raises(FileExistsError):
        freeze_evaluation(left_dir, config, cases, partition="development", client="python")


def test_checkpoint_override_preserves_policy_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy = {"kind": "hold", "model": {"device": "cpu"}, "checkpoint": "before"}
    config = {"backend": "libero", "policy": policy}
    assert with_checkpoint(config) == config
    overridden = with_checkpoint(config, Path("new-adapter"))
    assert overridden == {**config, "policy": {**policy, "kind": "model", "checkpoint": str(tmp_path / "new-adapter")}}
    assert config["policy"]["kind"] == "hold" and config["policy"]["checkpoint"] == "before"


def test_external_driver_keeps_policy_config_without_loading_checkpoint():
    configured = {"kind": "model", "checkpoint": "unneeded-external-checkpoint"}
    provenance = policy_provenance({"policy": configured}, "mcp")
    assert provenance == configured and provenance is not configured


def test_frozen_plan_verifies_adapter_artifacts_without_loading_model(tmp_path):
    checkpoint = tmp_path / "adapter"
    weights = checkpoint / "adapter/adapter_model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"trained weights")
    digest = sha256(weights.read_bytes()).hexdigest()
    (checkpoint / "checkpoint.json").write_text(
        json.dumps(
            {
                "version": 1,
                "artifacts": {"adapter/adapter_model.safetensors": digest},
                "run": {"config": {"source": "pinned_model", "revision": "a" * 40, "subfolder": ""}},
            }
        )
    )
    config = {"backend": "libero", "policy": {"kind": "model", "checkpoint": str(checkpoint)}}
    cases = catalog.select_cases(config, "development")
    plan = freeze_evaluation(tmp_path, config, cases, partition="development", client="python")
    assert plan["policy"]["adapter_sha256"] == digest
    assert plan["policy"]["checkpoint_base"]["revision"] == "a" * 40
    weights.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checksum"):
        freeze_evaluation(tmp_path, config, cases, partition="development", client="python")


def test_qualification_clean_source_and_fixed_t08_reset():
    revision = "a" * 40
    for task in ("relay", "composition", "t08"):
        cfg = {"backend": "alphagym", "simulator": {"task": task, "source_commit": revision, "allow_dirty": True}}
        check_qualification(cfg, {"commit": revision, "dirty_diff_sha256": "b" * 64})
        with pytest.raises(ValueError, match="clean, explicitly pinned"):
            check_qualification(cfg, qualification=True)
        cfg["simulator"].pop("allow_dirty")
        check_qualification(cfg, {"commit": revision}, qualification=True)
        with pytest.raises(ValueError, match="does not match"):
            check_qualification(cfg, {"commit": revision, "dirty_diff_sha256": "b" * 64}, qualification=True)
        with pytest.raises(ValueError, match="does not match"):
            check_qualification(cfg, {"commit": revision, "fallback_assets": True}, qualification=True)
    assert backend_variant({"backend": "alphagym"}) != backend_variant(
        {"backend": "alphagym", "simulator": {"task": "relay"}}
    )
    fixed = {"task_id": "t08", "reset_sha256": "c" * 64}
    assert reset_provenance({**fixed, "seed": 0}) == reset_provenance({**fixed, "seed": 1})
    assert reset_provenance(fixed)["realized_reset_sha256"] is not None
    assert reset_provenance({"seed": 0})["realized_reset_sha256"] is None


def test_episode_comparison_uses_observed_evidence_and_ignores_model_and_checkout_path():
    def manifest(root, driver):
        config = {"backend": "alphagym", "simulator": {"source_root": root}, "policy": {"kind": driver}}
        return {
            "complete": True,
            "case": {"id": "relay-0"},
            "driver": driver,
            "recording": "turns",
            "provenance": {
                "resolved_config": config,
                "simulator": {"source_root": root, "commit": "a" * 40},
                "case_identity_sha256": "b" * 64,
                "tool_profile_sha256": "c" * 64,
                "realized_reset_sha256": "d" * 64,
                "embodiment_sha256": "e" * 64,
                "reliability_sha256": "f" * 64,
                "mode": "bounded_auto",
                "managed_ceiling": "bounded_auto",
            },
        }

    left, right = manifest("/local", "oracle"), manifest("/other", "model")
    assert compare_episode_identities(left, right) == {"comparable": True, "differences": [], "missing": []}
    invalid = manifest("/local", "model")
    invalid["provenance"]["tool_profile_sha256"] = ""
    assert compare_episode_identities(invalid, invalid)["missing"] == ["tool_profile_sha256"]
    right["provenance"]["resolved_config"]["runtime"] = {"max_calls": 12}
    right["provenance"]["simulator"]["commit"] = "f" * 40
    right["provenance"].pop("realized_reset_sha256")
    comparison = compare_episode_identities(left, right)
    assert not comparison["comparable"]
    assert set(comparison["differences"]) == {"runtime", "runtime_identity_sha256"}
    assert comparison["missing"] == ["realized_reset_sha256"]
    assert not compare_episode_identities({}, {})["comparable"]
