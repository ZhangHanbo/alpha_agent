from pathlib import Path

import pytest

from alpha_agent.rigo.recording import EpisodeBundle
from alpha_agent_sdk import ContractError, Rigo, recordings


def _episode(path, backend="alphagym"):
    bundle = EpisodeBundle(
        path,
        {"id": "demo"},
        driver="scripted",
        mode="bounded_auto",
        recording="turns",
        provenance={"resolved_config": {"backend": backend}},
    )
    bundle.emit("session.started")
    bundle.persist_result(
        {
            "status": "completed",
            "score": {"success": False},
            "history": [],
            "evaluator_annex": {"private_state": "excluded"},
        }
    )
    bundle.emit("session.finished")
    bundle.finalize()


def test_review_export_and_integrity_before_resimulation(tmp_path):
    directory = tmp_path / "ep0"
    _episode(directory)
    client = Rigo()
    assert client.inspect(directory).result.score.success is False
    assert client.validate(directory).valid
    output = tmp_path / "report.html"
    rendered = client.replay(directory, output=output)
    assert Path(rendered.output) == output
    assert rendered.deterministic is None
    assert "private_state" not in output.read_text()
    with pytest.raises(FileExistsError):
        client.replay(directory, output=output)
    with pytest.raises(ContractError):
        client.replay(directory, output=directory / "export.html")
    (directory / "result.json").write_text("{}")
    assert not recordings.validate(directory).valid
    with pytest.raises(ContractError):
        client.resimulate(directory, output=tmp_path / "repeated")


def test_resimulation_only_uses_a_trusted_simulation_backend(tmp_path, monkeypatch):
    from alpha_agent.rigo.app import bundles

    def rerun(path, *, record, output):
        assert record == "full" and path == tmp_path / "original"
        return {
            "output": str(output),
            "deterministic": False,
            "first_different_turn": 0,
            "original_calls": 1,
            "replay_calls": 0,
        }

    monkeypatch.setattr(bundles, "resimulate", rerun)
    _episode(tmp_path / "original")
    report = recordings.resimulate(tmp_path / "original", output=tmp_path / "result")
    assert report.mode == "resimulate" and report.first_different_turn == 0
    assert report.deterministic is False
    _episode(tmp_path / "station", backend="station")
    with pytest.raises(ContractError):
        recordings.resimulate(tmp_path / "station", output=tmp_path / "rejected")
