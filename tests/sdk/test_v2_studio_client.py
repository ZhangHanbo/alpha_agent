"""Client tests without an HTTP server or a simulator installation."""

from io import BytesIO
import json

import pytest

from alpha_agent_sdk import StudioClient
from alpha_agent_sdk.client import StudioError


@pytest.fixture
def transport(monkeypatch):
    replies = []
    requests = []

    class Connection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 8766 and timeout > 0

        def request(self, method, path, body, headers):
            requests.append((method, path, json.loads(body) if body else None, headers))

        def getresponse(self):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            response = BytesIO(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
            response.status = 409 if isinstance(reply, dict) and "detail" in reply else 200
            return response

        def close(self):
            pass

    monkeypatch.setattr("alpha_agent_sdk.client.HTTPConnection", Connection)
    monkeypatch.setattr("alpha_agent_sdk.client.sleep", lambda _: None)
    return requests, replies


def test_catalogs_develop_submit_wait_and_export(transport, tmp_path):
    requests, replies = transport
    client = StudioClient()
    for name in ["harnesses", "environments", "experience", "artifacts", "experiments"]:
        replies.append({name: [{"id": "x"}]})
        assert getattr(client, name).list() == [{"id": "x"}]
    settings = {"harness": "aspire", "environment": "libero-pro", "task": "suite:1"}
    replies.extend([{"id": "dev"}, {"status": "running"}, {"status": "completed", "artifact": "frozen"}])
    artifact = client.develop(**settings, seeds=range(51, 53))
    assert artifact == "frozen"
    assert requests[5][1] == "/api/v2/development" and requests[5][2]["seeds"] == [51, 52]
    replies.extend([{"id": "score"}, {"status": "completed"}, {"summary": [{"cost_usd": None}]}])
    run = client.evaluate(**settings, id="score", seeds=[1], artifact=artifact, revision_limits=(0, 2))
    assert requests[-1][2] == {**settings, "id": "score", "seeds": [1], "artifact": artifact, "revision_limits": [0, 2]}
    report = run.wait()
    assert report.summary() == [{"cost_usd": None}]
    assert json.loads(report.export(tmp_path).read_text()) == report
    assert requests[-1][1] == "/api/v2/experiments/score/report"


def test_reconnect_resumes_events_without_duplicates(transport):
    requests, replies = transport
    replies.extend(
        [
            b': keepalive\n\nid: 1\ndata: {"seq": 1}\n\ndata: {"seq": 2}\r\n\r\n',
            {"status": "running"},
            ConnectionResetError(),
            b'data: {"seq": 2}\n\nevent: done\ndata: {"seq": 3}\n\n',
            {"status": "completed"},
        ]
    )
    run = StudioClient().experiment("abc")
    assert list(run.events(after=1)) == [{"seq": 2}, {"seq": 3}]
    streams = [(path, headers["Last-Event-ID"]) for _, path, _, headers in requests if path.endswith("/events")]
    assert streams == [("/api/v2/experiments/abc/events", i) for i in ("1", "2", "2")]
    replies.extend([{"episodes": [{"id": "ep"}]}, {"status": "cancelled"}])
    assert run.episodes() == [{"id": "ep"}]
    assert run.stop() == {"status": "cancelled"}
    assert requests[-1][:3] == ("POST", "/api/v2/experiments/abc/stop", {})


def test_no_remote_authority_or_blind_mutation_retries(transport):
    requests, replies = transport
    with pytest.raises(ValueError, match="loopback"):
        StudioClient("http://other.test")
    run = StudioClient().experiment("failed")
    replies.extend([ConnectionResetError(), {"detail": "already claimed"}, {"status": "failed", "error": "timeout"}])
    with pytest.raises(ConnectionResetError):
        run.stop()
    assert len(requests) == 1
    with pytest.raises(StudioError, match="already claimed") as error:
        run.status()
    assert error.value.status == 409
    with pytest.raises(StudioError, match="timeout"):
        run.wait()


def test_episode_event_generator_supplies_a_resume_cursor(transport):
    requests, replies = transport
    replies.extend([b'id: 8\ndata: {"seq": 8, "episode_id": "e"}\n\n', {"status": "completed"}])
    stream = StudioClient().episode_events("e", after=7)
    assert not requests
    assert list(stream) == [{"seq": 8, "episode_id": "e"}]
    assert requests[0][1] == "/api/v2/episodes/e/events" and requests[0][3]["Last-Event-ID"] == "7"
    assert requests[1][1] == "/api/v2/episodes/e"
