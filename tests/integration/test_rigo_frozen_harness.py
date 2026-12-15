"""Verify prepared programs on a second run, including reset and tool isolation."""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from alpha_agent.integrations.harnesses import _method
from alpha_agent.rigo.app import episodes, harnesses, teacher
from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from tests.fakes import FakeBackend, make_case


class WitnessBackend(FakeBackend):
    def reset(self, case):
        observation = super().reset(case)
        self.case_identity["reset_sha256"] = fingerprint(case["seed"])
        return observation


@dataclass
class ProgramResult:
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    @contextmanager
    def worker(*_args, **_kwargs):
        yield WitnessBackend(success_after=1)

    def program(port, _tools, source, **_options):
        assert source == "pass"
        response = port.call("ee_move", {"arm": "arm", "position": [0.1, 0, 1]})
        assert response["receipt"]["status"] == "ok"
        return ProgramResult()

    def complete(messages):
        model.audit.append({"prompt_sha256": fingerprint(messages)})
        return SimpleNamespace(text="pass")

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    monkeypatch.setattr(harnesses, "open_backend", worker)
    monkeypatch.setattr(_method, "run_program", program)
    model = SimpleNamespace(
        profile=SimpleNamespace(images=False),
        identity={"model": "fixture"},
        audit=[],
        preflight=lambda: None,
        complete=complete,
    )
    held = make_case("held", seed=3, split="final", partition="final")
    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
        "harness": {"kind": "aspire", "settings": {"vision": False}},
        "recording": "turns",
        "tools": "matched-arm",
        "cases": [make_case("draft", seed=1), make_case("verify", seed=2), held],
    }
    run = harnesses.make_harness_run(config, model=model)
    run.prepare(harnesses.harness_config(config), [held], tmp_path / "first", partition="final", qualification=True)
    path = tmp_path / "first.development/harness-artifact.json"
    config["harness"]["artifact"] = path
    return config, held, model, path


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_artifact_reload_rejects_reset_aliases_under_new_case_ids(frozen, seed, tmp_path):
    config, held, model, path = frozen
    evidence = read_json(path)["preparation"]
    assert evidence["model_completions"] == model.audit and len(model.audit) == 1
    assert [row["case_id"] for row in evidence["trials"]] == ["draft", "verify"]
    restored = harnesses.make_harness_run(config, model=model)
    config = harnesses.harness_config(config)
    config["harness"]["artifact"] = str(path)
    restored.prepare(config, [held], tmp_path / "second", partition="final", qualification=True)
    with episodes.hosted_episode(config, {**held, "seed": seed}, tmp_path / "episode", driver="aspire") as episode:
        if seed == 3:
            assert restored.drive(episode)["explicit_finish"]
            episode.finish()
        else:
            with pytest.raises(ValueError, match="aliases"):
                restored.drive(episode)
            assert not episode.adapter.commands


def test_artifact_reload_checks_program_and_bindings_before_execution(frozen, tmp_path):
    config, held, model, path = frozen
    config["tools"] = {"profile": "matched-arm", "bindings": {"alias": "ee_move"}}
    restored = harnesses.make_harness_run(config, model=model)
    config["harness"]["artifact"] = str(path)
    with episodes.hosted_episode(
        harnesses.harness_config(config), held, tmp_path / "episode", driver="aspire"
    ) as episode:
        with pytest.raises(ValueError, match="tool bindings"):
            restored.drive(episode)
        assert not episode.adapter.commands
    document = read_json(path)
    document["artifact"]["program"] = "modified"
    changed = tmp_path / "modified.json"
    write_new_json(changed, document)
    config["harness"]["artifact"] = changed
    with pytest.raises(ValueError, match="checksum"):
        harnesses.make_harness_run(config, model=model)


def test_legacy_artifacts_are_readable_but_cannot_qualify(tmp_path):
    path = tmp_path / "old.json"
    write_new_json(path, {"program": "pass"})
    config = {"harness": {"kind": "aspire", "artifact": path}}
    with pytest.warns(UserWarning, match="ineligible"):
        method = harnesses.make_harness_run(config, model=object())
    assert method.artifact == {"program": "pass"}
    with pytest.raises(ValueError, match="Qualification requires"):
        method.prepare(config, [], tmp_path / "run", partition="final", qualification=True)


@pytest.mark.parametrize("harness", [{"kind": "aspire"}, {"kind": "rax"}, {"kind": "cap", "artifact": "unread.json"}])
def test_unsupported_api_teachers_fail_before_opening_a_worker_or_requesting_credentials(harness, tmp_path):
    config = {"backend": "alphagym", "teacher": {"kind": "api"}, "harness": harness}
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="per-episode"):
        teacher.run_teacher_campaign(config, [make_case(split="train", partition="train")], output)
    assert not output.exists()


def test_api_profile_listing_does_not_resolve_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("RIGO_ISOLATED_TEST_KEY", raising=False)
    local = tmp_path / "local.json"
    profile = {"model": "unused", "base_url": "https://unused.test", "key_env": "RIGO_ISOLATED_TEST_KEY"}
    write_new_json(local, {"api_models": {"alpha": profile}})
    assert harnesses.api_profile_names(local) == ["alpha"]
    with pytest.raises(ValueError, match="Missing model credential"):
        harnesses.api_client("alpha", local)
