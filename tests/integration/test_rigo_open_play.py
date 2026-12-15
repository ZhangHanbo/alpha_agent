"""Exercise copied Open Tabletop launches and separate operator reviews."""

from contextlib import contextmanager

import pytest
from starlette.testclient import TestClient

from alpha_agent.rigo.app import drivers, episodes
from alpha_agent.rigo.app.play import play, play_case
from alpha_agent.rigo.app.remote_models import ModelProfiles
from alpha_agent.rigo.interfaces.console import create_app
from alpha_agent.rigo.contracts.open_task import OPEN_TABLETOP_PROFILE, OPEN_TABLETOP_TASK, make_open_case
from alpha_agent.rigo.core.digest import file_sha256
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.recording import EpisodeBundle, validate_bundle
from tests.fakes import FakeBackend, make_case


TOKEN = "open-tabletop-test"
BASE_URL = "http://127.0.0.1:8765"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
REVIEW = {"verdict": "met", "note": "  Checked by an operator.  "}
INSTRUCTION = "Move the fixture arm to the left."


@pytest.fixture
def open_run(tmp_path, monkeypatch):
    case = make_open_case(INSTRUCTION)
    settings = tmp_path / "local.json"
    write_new_json(
        settings,
        {"model_profiles": {"fixture": {"method": "model", "label": "Fixture", "model": {"source": "./unused"}}}},
    )
    profile = tmp_path / f"{OPEN_TABLETOP_PROFILE}.json"
    write_new_json(profile, {"backend": "alphagym", "simulator": {"task": OPEN_TABLETOP_TASK}, "recording": "turns"})
    root = tmp_path / "runs"
    app = create_app(root, token=TOKEN, config_paths=[profile], local_config=settings)
    with TestClient(app, base_url=BASE_URL, headers=AUTH) as client:
        resolved = client.post(
            "/api/config/resolve",
            json={
                "environment": OPEN_TABLETOP_TASK,
                "task": OPEN_TABLETOP_PROFILE,
                "method": "model",
                "profile": "fixture",
                "instruction": INSTRUCTION,
                "mode": "bounded_auto",
                "step_mode": False,
            },
        )
    assert resolved.status_code == 200, resolved.text
    config = resolved.json()
    assert config["cases"] == [case]
    assert config["policy"] == {"kind": "model", "profile": "fixture"}

    @contextmanager
    def open_worker(_name, _config, **_):
        backend = FakeBackend(
            scores={0: {"scored": False}, 1: {"scored": False}},
            observations={0: {"instruction": INSTRUCTION}, 1: {"instruction": INSTRUCTION}},
        )
        yield backend

    def act(observation, _tools, history):
        assert observation["instruction"] == INSTRUCTION
        if not history:
            return {"tool": "ee_move", "args": {"arm": "arm", "position": [-0.1, 0.0, 1.0]}}
        return None

    def model_factory(config, _):
        assert config["policy"]["model"]["local_files_only"] is True
        return act

    monkeypatch.setattr(episodes, "open_registered_worker", open_worker)
    monkeypatch.setattr(drivers, "make_policy", model_factory)
    output = root / "open"
    with ModelProfiles(settings) as model_profiles:
        result = play(config, output, model_profiles=model_profiles)
    return root, output / "episodes" / "00000", case, settings, result


def test_copied_open_configuration_plays_without_creating_a_benchmark_plan(open_run):
    root, episode, case, _, result = open_run
    assert result["case_id"] == case["id"]
    assert result["status"] == "completed"
    assert result["controls"] == 1
    assert result["score"]["scored"] is False
    output = root / "open"
    assert read_json(output / "run.json")["ended"]
    assert read_json(output / "protocol.json")["ordered_cases"] == [case]
    assert read_json(output / "summary.json")["native_success"] == {"count": 0, "rate": None}
    assert not (output / "evaluation-plan.json").exists()
    assert validate_bundle(episode) == {"valid": True, "complete": True, "errors": []}


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"runtime": {"mode": "supervised"}}, "Interactive approvals"),
        ({"step_mode": True}, "Interactive approvals"),
        ({"policy": {"kind": "hold"}}, "Headless play requires"),
        ({"simulator": {"task": "relay"}}, "Open Tabletop"),
        ({"cases": []}, "exactly one open case"),
    ],
)
def test_headless_play_rejects_interactive_or_benchmark_configurations(overrides, reason):
    config = {
        "backend": "alphagym",
        "simulator": {"task": OPEN_TABLETOP_TASK},
        "cases": [make_open_case(INSTRUCTION)],
        "policy": {"kind": "model"},
        **overrides,
    }
    with pytest.raises(ValueError, match=reason):
        play_case(config)


def test_authenticated_review_writes_one_sidecar_without_changing_the_episode(open_run):
    root, episode, _, settings, _ = open_run
    manifest_hash = file_sha256(episode / "manifest.json")
    before = {path.relative_to(episode): file_sha256(path) for path in episode.rglob("*") if path.is_file()}
    params = {"run": "open", "episode": episode.name}
    with TestClient(create_app(root, token=TOKEN, local_config=settings), base_url=BASE_URL) as client:
        assert client.put("/api/review", params=params, json=REVIEW).status_code == 403
        assert client.get("/api/review", params=params, headers=AUTH).status_code == 404
        outside_origin = {**AUTH, "Origin": "http://example.test"}
        assert client.put("/api/review", params=params, headers=outside_origin, json=REVIEW).status_code == 403
        invalid = client.put("/api/review", params=params, headers=AUTH, json={"verdict": "native_success"})
        assert invalid.status_code == 400
        saved = client.put("/api/review", params=params, headers=AUTH, json=REVIEW)
        assert saved.status_code == 200, saved.text
        review = saved.json()
        assert review["version"] == "rigo.operator-review/v1"
        assert review["manifest_sha256"] == manifest_hash
        assert review["verdict"] == "met"
        assert review["note"] == REVIEW["note"].strip()
        assert client.get("/api/review", params=params, headers=AUTH).json() == review

    assert read_json(episode.parent.parent / "reviews" / f"{episode.name}.json") == review
    after = {path.relative_to(episode): file_sha256(path) for path in episode.rglob("*") if path.is_file()}
    assert before == after
    assert read_json(episode / "result.json")["score"]["scored"] is False
    assert validate_bundle(episode)["valid"]


def test_review_rejects_active_benchmark_and_escaping_paths(open_run):
    root, episode, case, settings, _ = open_run
    active_path = root / "active" / "episodes" / "00000"
    active = EpisodeBundle(active_path, case, driver="manual", mode="supervised", recording="turns")
    benchmark_path = root / "benchmark" / "episodes" / "00000"
    benchmark = EpisodeBundle(benchmark_path, make_case(), driver="oracle", mode="bounded_auto", recording="turns")
    benchmark.emit("session.started")
    benchmark.emit("session.finished")
    benchmark.finalize({"status": "completed", "score": {"success": True}, "history": [], "evaluator_annex": {}})
    assert validate_bundle(benchmark_path)["valid"]
    try:
        app = create_app(root, token=TOKEN, local_config=settings)
        with TestClient(app, base_url=BASE_URL, headers=AUTH) as client:
            for run, status in [("active", 409), ("benchmark", 404), ("../open", 404)]:
                result = client.put("/api/review", params={"run": run, "episode": episode.name}, json=REVIEW)
                assert result.status_code == status, result.text
            result = client.put("/api/review", params={"run": "open", "episode": "../00000"}, json=REVIEW)
            assert result.status_code == 400
    finally:
        active.finalize(complete=False)
    assert not list(root.glob("*/reviews"))


def test_review_cannot_be_moved_to_a_different_sealed_episode(open_run):
    root, episode, _, settings, _ = open_run
    reviews = episode.parent.parent / "reviews"
    reviews.mkdir()
    target = reviews / f"{episode.name}.json"
    stale = {"version": "rigo.operator-review/v1", "manifest_sha256": "0" * 64, **REVIEW}
    write_new_json(target, stale)
    where = {"run": "open", "episode": episode.name}
    app = create_app(root, token=TOKEN, local_config=settings)
    with TestClient(app, base_url=BASE_URL, headers=AUTH) as client:
        assert client.get("/api/review", params=where).status_code == 409
        assert client.put("/api/review", params=where, json=REVIEW).status_code == 409
    assert read_json(target) == stale


def test_review_rejects_a_symlinked_sidecar_directory(open_run, tmp_path):
    root, episode, _, settings, _ = open_run
    outside = tmp_path / "outside"
    outside.mkdir()
    (episode.parent.parent / "reviews").symlink_to(outside, target_is_directory=True)
    app = create_app(root, token=TOKEN, local_config=settings)
    with TestClient(app, base_url=BASE_URL, headers=AUTH) as client:
        response = client.put("/api/review", params={"run": "open", "episode": episode.name}, json=REVIEW)
    assert response.status_code == 404
    assert not list(outside.iterdir())
