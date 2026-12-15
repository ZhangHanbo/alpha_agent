"""Loopback transport shared by Studio client versions."""

from io import BytesIO
import json

import pytest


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
