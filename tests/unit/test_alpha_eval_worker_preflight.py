"""Research preflight checks the actual worker's reset requests without making an environment."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.backends import alphagym_env
from alpha_agent.rigo.eval import catalog


def test_preflight_uses_selected_instances_and_does_not_launch():
    seen = []

    def check(name, *, task, **options):
        seen.append((name, task, options))
        return {"case": {"instance": options["instance"], "seed": options["seed"]}}

    gym = SimpleNamespace(resolve_case=object(), preflight=check)
    adapter = SimpleNamespace(_options={"image_size": 256})
    cases = [{"schema": "alpha_gym_case/v2", "instance": i, "seed": 0} for i in (17, 2)]
    alphagym_env._preflight(gym, adapter, "libero_classic", "libero_spatial/0", cases)
    assert seen == [("libero_classic", "libero_spatial/0", dict(image_size=256, seed=0, instance=i)) for i in (17, 2)]
    with pytest.raises(ValueError, match="manifest_sha256"):
        alphagym_env._preflight(
            gym, adapter, "libero_classic", "libero_spatial/0", [{**cases[0], "manifest_sha256": "changed"}]
        )


def test_preflight_keeps_legacy_worker_and_binds_named_layout():
    alphagym_env._preflight(SimpleNamespace(), None, "dual_franka", "block_transfer", [{"seed": 42}])
    assert alphagym_env._options("autolife", "mobile_push", {}, {"instance": "layout"}) == {"instance_id": "layout"}
    gym = SimpleNamespace(resolve_case=object())
    with pytest.raises(ValueError, match="endpoint"):
        alphagym_env._preflight(gym, SimpleNamespace(_options={}), "behavior_1k", "example", [{"seed": 0}])


def test_preflight_checks_engine_before_world_creation(monkeypatch):
    monkeypatch.setattr(alphagym_env, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match="pybullet"):
        alphagym_env._preflight(
            SimpleNamespace(resolve_case=object()), None, "dual_franka", "block_transfer", [{"seed": 42}]
        )


def test_composition_discovery_does_not_reuse_a_stale_checkout(monkeypatch):
    calls = []

    def read(*args):
        calls.append(1)
        return [{"id": str(len(calls))}]

    monkeypatch.setattr(catalog, "_catalog_rows", read)
    assert catalog.composition_catalog("/python", "/root", "dev") != catalog.composition_catalog(
        "/python", "/root", "dev"
    )


@pytest.mark.cross_repo
def test_research_catalog_filters_exact_case_in_the_worker():
    gym = pytest.importorskip("alpha_gym.evaluation.cohorts")
    root = Path(gym.__file__).resolve().parents[2]
    simulator = {
        "source_root": str(root),
        "env_id": "libero_classic",
        "env_task": "libero_spatial/0",
        "env_options": {"instance": 17, "image_size": 256, "source_root": "/private/checkout"},
    }
    (case,) = catalog.research_cases(simulator, "development")
    assert case["instance"] == 17 and case["options"] == {"image_size": 256}
    assert "/private/checkout" not in json.dumps(case)
    simulator.update(env_id="robocasa365", env_task="OpenDrawer", env_options={"instance": 12})
    (case,) = catalog.research_cases(simulator, "pretrain")
    assert case["instance"] == 12 and case["native_split"] == "pretrain"
    simulator["env_options"]["split"] = "target"
    with pytest.raises(ValueError, match="conflicts"):
        catalog.research_cases(simulator, "pretrain")


@pytest.mark.cross_repo
def test_worker_build_preflights_without_opening_pybullet(monkeypatch):
    gym = pytest.importorskip("alpha_gym")
    monkeypatch.setattr(alphagym_env, "_checkout_identity", lambda *_: {})
    monkeypatch.setattr(alphagym_env, "find_spec", lambda *_: True)
    monkeypatch.setattr(gym, "make_env", lambda *_: pytest.fail("Preflight opened a world"))
    config = {
        "env_id": "dual_franka",
        "env_task": "block_transfer",
        "_preflight_cases": [{"seed": 33, "direction": "left_to_right"}],
    }
    backend = alphagym_env.build(config)
    assert backend.case_identity == {}
    with pytest.raises(ValueError, match="direction"):
        alphagym_env.build({**config, "_preflight_cases": [{"direction": "unknown"}]})
