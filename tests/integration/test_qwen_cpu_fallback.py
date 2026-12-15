"""Snapshot and modality checks without staging model weights or opening a listener."""

import base64
from hashlib import sha256
from io import BytesIO
import json
import subprocess
from types import SimpleNamespace

from PIL import Image
import pytest

from deploy.rigo import serve_qwen_cpu as server


def test_cpu_fallback_requires_the_exact_snapshot(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights").write_bytes(b"incomplete")
    monkeypatch.setattr(server, "SHARDS", {"weights": sha256(b"fixture").hexdigest()})
    with pytest.raises(ValueError, match="Mismatch"):
        server.verify_snapshot(model)
    (model / "weights").write_bytes(b"fixture")
    (model / "config.json").write_bytes(b"{}")
    blob = subprocess.check_output(["git", "hash-object", "--stdin"], input=b"{}").decode().strip()
    record = {"id": server.MODEL, "sha": server.REVISION, "siblings": [{"rfilename": "config.json", "blobId": blob}]}
    (tmp_path / "source.json").write_text(json.dumps(record))
    server.verify_snapshot(model)
    (model / "config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Metadata"):
        server.verify_snapshot(model)


def test_cpu_fallback_projects_only_attached_rgb_and_public_tools():
    with pytest.raises(ValueError, match="Inline"):
        server.image_block({"type": "image_url", "image_url": {"url": "file:///hidden"}})
    data = BytesIO()
    Image.new("RGB", (4, 4), color="blue").save(data, format="PNG")
    rgb = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()},
    }
    processor = SimpleNamespace(apply_chat_template=lambda messages, **kw: (messages, kw))
    body = {"messages": [{"role": "user", "content": [rgb]}], "tools": [{"function": {"name": "acknowledge"}}]}
    messages, kwargs = server.prepare(body, processor)
    assert "acknowledge" in messages[0]["content"] and kwargs["enable_thinking"] is False
    assert messages[1]["content"][0]["image"].getpixel((0, 0)) == (0, 0, 255)
