"""Cross-repository contracts, entirely offline with in-memory policy steps."""

import json

import pytest

from alpha_agent.rigo.evaluation import benchmark

pytestmark = pytest.mark.cross_repo
FRANKA = {"name": "dual_franka", "protocol": "franka_dual_pnp_compose/v1", "split": "dev"}
BEHAVIOR = {"name": "behavior_1k", "protocol": "behavior_1k/2026"}
WORKERS = "ALPHA_GYM_BEHAVIOR_WORKERS"


@pytest.fixture(autouse=True)
def gym():
    from alpha_gym.evaluation import cohorts

    return cohorts


@pytest.mark.parametrize(
    "environment,count",
    [
        (FRANKA, 120),
        ({**FRANKA, "split": "eval"}, 1200),
        ({"name": "libero_classic", "protocol": "libero_classic/v1", "suite": "spatial"}, 500),
        ({"name": "libero_pro", "protocol": "libero_pro/v1", "suite": "goal", "perturbation": "task"}, 500),
        ({"name": "robocasa365", "protocol": "robocasa365/v1", "task_set": "target50", "split": "target"}, 2500),
        ({"name": "robocasa365", "protocol": "robocasa365/v1", "task_set": "target50", "split": "pretrain"}, 2500),
        (BEHAVIOR, 1000),
    ],
)
def test_offline_selection(environment, count):
    population = benchmark.plan(environment)
    cases = population["cases"]
    assert len(cases) == len({c["case_id"] for c in cases}) == count
    assert all(c["protocol_id"] == environment["protocol"] and c["env_id"] == environment["name"] for c in cases)
    assert all(c["split"] == population["split"] for c in cases)


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "libero_pro"},
        {"protocol": "fake/v1"},
        {"seed": 0},
        {"instance": 0},
        {"horizon": 100},
        {"success": True},
        {"retries": 2},
        {"suite": "goal"},
        {"split": "train"},
        {"endpoint_provider": "untrusted:plugin"},
    ],
)
def test_cannot_override_native_protocol_settings(bad):
    with pytest.raises(ValueError):
        benchmark.plan({**FRANKA, **bad})


def test_preflight_refuses_incompatible_engine_without_launch(monkeypatch):
    from alpha_gym.evaluation import qualification

    monkeypatch.setattr(qualification, "engine_identity", lambda: {})
    with pytest.raises(ValueError, match="engine"):
        benchmark.preflight(FRANKA)


def test_worker_map_is_local_and_complete(monkeypatch, tmp_path, gym):
    from alpha_gym import Case

    monkeypatch.delenv(WORKERS, raising=False)
    with pytest.raises(ValueError, match=WORKERS):
        benchmark.preflight(BEHAVIOR)
    path = tmp_path / "workers.json"
    path.write_text("{}")
    monkeypatch.setenv(WORKERS, str(path))
    with pytest.raises(ValueError, match=WORKERS):
        benchmark.preflight(BEHAVIOR)
    selected = benchmark.plan(BEHAVIOR)
    mapping = {f"{c['task_id']}/{c['split']}/{c['instance']}": "worker:55000" for c in selected["cases"]}
    path.write_text(json.dumps(mapping))
    benchmark.preflight(BEHAVIOR)
    assert "worker:55000" not in json.dumps(benchmark.plan(BEHAVIOR))
    record = {k: v for k, v in selected["cases"][0].items() if k != "case_id"}

    def capture(protocol, **options):
        assert protocol == "behavior_1k/2026"
        assert options["endpoint_provider"](Case.from_record(record)) == "worker:55000"
        assert options["filters"] == {}
        return {"trials": []}

    monkeypatch.setattr(gym, "evaluate", capture)
    benchmark.run(BEHAVIOR, lambda *_: None, output=tmp_path, name="fixture", version="test")


def test_native_bridge_uses_exact_complete_journal_and_counts_zero_as_valid(monkeypatch, tmp_path):
    from alpha_gym.evaluation import external

    def timeout(case, entry, policy, endpoint_provider):
        assert endpoint_provider is None
        return dict(
            success=False,
            control_steps=entry["horizon"],
            terminated=False,
            truncated=True,
            reset={**case.record(), "horizon": entry["horizon"]},
            horizon=entry["horizon"],
        )

    monkeypatch.setattr(external, "_attempt", timeout)
    environment = {"name": "libero_classic", "protocol": "libero_classic/v1", "suite": "spatial"}
    result = benchmark.run(environment, lambda *_: None, output=tmp_path, name="fixture", version="test")
    rows = [json.loads(row) for row in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert json.loads((tmp_path / "manifest.json").read_text())["population_sha256"] == rows[0]["population_sha256"]
    assert result["native_summary"] == rows[-1]
    assert result["official_sr"] == 0.0
    assert len(result["trials"]) == 500 and all(t["completed"] and t["controls"] > 0 for t in result["trials"])
    assert benchmark.verify(environment, tmp_path) == result


def test_cancellation_before_first_case_has_no_attempts(tmp_path):
    result = benchmark.run(FRANKA, lambda *_: None, output=tmp_path, name="test", version="1", cancelled=lambda: True)
    assert result == {"status": "cancelled", "trials": [], "native_summary": {}}
    assert list(tmp_path.iterdir()) == []


def test_cancel_mid_prediction_preserves_prior_result_and_discards_pending_action(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from alpha_gym import Case, catalog

    env = {"name": "libero_classic", "protocol": "libero_classic/v1", "suite": "spatial"}
    resets, predictions, steps = [], [], []

    def launch(case):
        entry = catalog.task_entry(case.env_id, case.task_id)
        info = {
            **case.record(),
            "control_step": 0,
            "horizon": entry["horizon"],
            "init_mode": "saved",
            "libero_revision": entry["revision"],
            "identity": {"libero": {"initial_state_index": case.instance, "bddl_sha256": entry["bddl_sha256"]}},
        }
        obs = dict(instruction="test", cameras={}, proprioception=[])

        def step(action):
            steps.append(action)
            return obs, 0, True, False, {"control_step": 1, "success": True}

        return nullcontext(
            SimpleNamespace(
                reset=lambda: (obs, info), camera_names=(), action_spec=SimpleNamespace(contract="fixture"), step=step
            )
        )

    class Policy:
        def reset(self):
            resets.append(1)

        def __call__(self, sensors, info, spec):
            predictions.append(1)
            return [0.0] * 7

    monkeypatch.setattr(Case, "open", launch)
    result = benchmark.run(
        env, Policy(), output=tmp_path, name="test", version="1", cancelled=lambda: len(predictions) == 2
    )
    assert result["status"] == "cancelled" and "official_sr" not in result and not result["native_summary"]
    first, second = result["trials"]
    assert first["completed"] and first["success"] and first["controls"] == 1
    assert not second["completed"] and second["success"] is None and second["controls"] is None
    assert len(resets) == len(predictions) == 2 and len(steps) == 1
    rows = [json.loads(row) for row in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["type"] for r in rows] == ["run", "start", "result", "start"]
    assert [first["case_id"], second["case_id"]] == [c["case_id"] for c in benchmark.plan(env)["cases"][:2]]


def test_cancel_at_franka_reset_uses_frozen_episode_id(monkeypatch, tmp_path):
    from alpha_gym.evaluation import franka, qualification

    monkeypatch.setattr(qualification, "engine_identity", lambda: {})
    opened = []

    def attempt(episode, policy, **kwargs):
        opened.append(episode)
        policy.reset()
        pytest.fail("Cancelled reset reached the policy")

    monkeypatch.setattr(franka, "_attempt", attempt)
    result = benchmark.run(
        FRANKA, lambda *_: None, output=tmp_path, name="test", version="1", cancelled=lambda: bool(opened)
    )
    assert result["status"] == "cancelled" and "official_sr" not in result
    (pending,) = result["trials"]
    assert pending["case_id"] == benchmark.plan(FRANKA)["cases"][0]["case_id"]
    assert pending["status"] == "cancelled" and pending["completed"] is False
    assert len(opened) == 1
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 2


def test_keyboard_interrupt_remains_a_user_interrupt(monkeypatch, gym, tmp_path):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(gym, "evaluate", stop)
    with pytest.raises(KeyboardInterrupt):
        benchmark.run(FRANKA, lambda *_: None, output=tmp_path, name="test", version="1", cancelled=lambda: False)
