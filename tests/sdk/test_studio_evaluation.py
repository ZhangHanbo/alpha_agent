"""A loopback wire fixture exercises the unmodified StudioClient without CAP or a model."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

import pytest

from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent_sdk import Rigo


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    submitted = []
    reports = {}
    metrics = {"cost_usd": 2, "elapsed_s": 0.25}
    profiles = dict(model="studio-model", tools="local", experience="empty", library_digest="f" * 64, init_mode="saved")

    class Handler(BaseHTTPRequestHandler):
        def send(self, value=None, *, event=None):
            data = json.dumps(value).encode() if event is None else f"data: {json.dumps(event)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if event is None else "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            submitted.append((self.path, payload))
            uid = payload["id"]
            report = {"id": uid, "status": "completed", "episodes": []}
            if self.path == "/api/v2/development":
                report.update(
                    role="task_debugging",
                    artifact="frozen-1",
                    metrics={**metrics, "cost_usd": 2.0},
                    provenance=dict(
                        scope="target_task",
                        harness={"name": payload["harness"], "version": "2.0"},
                        metrics_digest=fingerprint(metrics),
                        source_id=uid,
                        seeds=payload["seeds"],
                    ),
                )
            else:
                report.update(
                    revision_limits=payload.get("revision_limits", [0]),
                    task_preparation=dict(
                        artifact_id="frozen-1",
                        source_id=submitted[0][1]["id"],
                        metrics=metrics,
                    ),
                )
            reports[uid] = report
            self.send({"id": uid})

        def do_GET(self):
            parts = self.path.split("/")
            uid = parts[4]
            if parts[-1] == "report":
                self.send(reports[uid])
            elif parts[-1] == "events":
                kind = "development.completed" if "artifact" in reports[uid] else "experiment.completed"
                self.send(event={"seq": 1, "type": kind, "data": {"metrics": metrics}})
            else:
                self.send({"id": uid, "status": "completed", "config": profiles})

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        Path("rigo.local.json").write_text(
            json.dumps(
                {
                    "studio_url": f"http://127.0.0.1:{server.server_port}",
                    "private": "never-persist",
                }
            )
        )
        Path("aspire.json").write_text(
            json.dumps(
                {
                    "backend": "studio",
                    "harness": "aspire",
                    "environment": "libero-pro",
                }
            )
        )
        try:
            yield submitted
        finally:
            server.shutdown()
            thread.join()


def test_prepare_and_score_task_from_file_and_profile_pins(studio):
    rigo = Rigo(local="rigo.local.json")
    prepared = rigo.evaluation.prepare(
        "aspire.json",
        task="libero_object_swap:0",
        seeds=range(51, 66),
        role="task_debugging",
    )
    report = rigo.evaluation.evaluate(
        "aspire.json",
        prepared=prepared,
        seeds=range(1, 51),
        revision_limits=[0],
    )
    (prep_path, prep), (score_path, score) = studio
    assert prep_path == "/api/v2/development" and score_path == "/api/v2/experiments"
    assert prep["revision_limits"] == score["revision_limits"] == [0]
    assert prep["task"] == score["task"] == prepared.task == "libero_object_swap:0"
    assert score["seeds"] == list(range(1, 51)) and prep["seeds"] == list(range(51, 66))
    assert score["model"] == "studio-model" and score["library_digest"] == "f" * 64
    assert "artifact" not in prep and score["artifact"] == prepared.artifact == "frozen-1"
    assert report.task_preparation.source_id == prepared.id
    assert report.id != prepared.id
    assert json.loads((Path(report.output) / "report.json").read_text()) == report.to_dict()
    assert "development.completed" in (Path(prepared.output) / "events.jsonl").read_text()
    assert "never-persist" not in repr(studio) + repr(prepared) + repr(report)
    with pytest.raises(ValueError, match="disjoint"):
        rigo.evaluation.evaluate("aspire.json", prepared=prepared.output, seeds=[54])
    changed = json.loads(Path("aspire.json").read_text())
    with pytest.raises(ValueError, match="original tools"):
        rigo.evaluation.evaluate({**changed, "tools": "other"}, prepared=prepared, seeds=[1])
    with pytest.raises(ValueError, match="task_debugging"):
        rigo.evaluation.prepare("aspire.json", task=prepared.task, seeds=[52, 53], role="development")
    assert len(studio) == 2


def test_defaults_are_decided_by_studio_and_nonlocal_urls_are_rejected(studio):
    rigo = Rigo(local="rigo.local.json")
    config = json.loads(Path("aspire.json").read_text())
    prepared = rigo.evaluation.prepare(config, task="drawer:0", seeds=[51, 52])
    rigo.evaluation.evaluate(config, prepared=Path(prepared.output) / "prepared.json", seeds=[1])
    assert "revision_limits" not in studio[-1][1]
    with pytest.raises(ValueError, match="loopback"):
        rigo.evaluation.evaluate({**config, "studio_url": "http://example.org"}, prepared=prepared, seeds=[1])
    assert len(studio) == 2
