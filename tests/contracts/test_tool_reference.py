"""Bilingual documentation examples exercise the actual argument validators."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from alpha_agent.rigo.interfaces.sdk.registry import catalog


def test_generated_reference_tracks_every_tool(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from tool_reference import generate_tools

    generate_tools(tmp_path)
    tools = json.loads((tmp_path / "data/tools.json").read_text())
    assert [item["name"] for item in tools] == [item["name"] for item in catalog()]
    for item in tools:
        name = item["name"]
        schema = json.loads((tmp_path / "data/schemas" / f"tool-{name}.json").read_text())
        assert schema == item["parameters"]
        Draft202012Validator(schema).validate(item["example"])
        for locale, description in [("en", "description"), ("zh", "description_zh")]:
            location = tmp_path / locale / "reference"
            assert f"(tools/{name}.md)" in (location / "tools.md").read_text()
            page = (location / "tools" / f"{name}.md").read_text()
            assert item[description] in page and "Integration" in page
            assert "verification.verdict" in page
            assert json.dumps(item["example"], indent=2) in page
