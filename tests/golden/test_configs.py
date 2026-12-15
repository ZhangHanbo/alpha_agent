"""Freeze configuration loading using a portable checkout and home layout."""

import json
from pathlib import Path

from alpha_agent.rigo.app.legacy import load_legacy_config
from alpha_agent.rigo.app.config import load_config

from .conftest import normalize


SOURCE = Path(__file__).resolve().parents[2] / "alpha_agent"
EXAMPLE_LOCAL = SOURCE.parent / "rigo.local.example.json"


def packaged_configs():
    for namespace in ("agent", "rigo"):
        for path in sorted((SOURCE / namespace / "configs").glob("*.json")):
            yield f"{namespace}/{path.name}", path


def read_packaged(path_name, path, *, local=EXAMPLE_LOCAL):
    if path_name.startswith("rigo/"):
        return load_config(path, local=local).to_dict()
    return load_legacy_config(path)


def test_packaged_config_golden(tmp_path, monkeypatch, golden):
    fixture = json.loads(Path(__file__).with_name("local_paths.json").read_text(encoding="utf-8"))
    checkout = tmp_path / fixture["checkout"]
    checkout.mkdir(parents=True)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("HOME", str(tmp_path / fixture["home"]))

    example = checkout / "rigo.local.example.json"
    example.write_bytes(EXAMPLE_LOCAL.read_bytes())
    loaded = {name: read_packaged(name, path, local=example) for name, path in packaged_configs()}
    assert loaded
    local_fixture = checkout / "local-config.json"
    local_fixture.write_text(json.dumps({"backend": "alphagym", **fixture["overrides"]}), encoding="utf-8")
    loaded["rigo/local_paths.json"] = load_config(local_fixture, local=example).to_dict()
    golden("configs", normalize(loaded, path_root=str(tmp_path)))
