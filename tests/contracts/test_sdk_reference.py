"""Check generated public contracts on both Python targets without simulator or document dependencies."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

import alpha_agent_sdk as sdk
from alpha_agent_sdk import environments, policies, recordings
from scripts.generate_reference import generate

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    path = tmp_path_factory.mktemp("reference")
    generate(path)
    return path


def test_every_export_and_locale(reference):
    api = json.loads((reference / "data/api.json").read_text())
    expected = set(sdk.__all__)
    for module in (policies, recordings, environments):
        prefix = module.__name__.split(".")[-1]
        expected.update(f"{prefix}.{symbol}" for symbol in module.__all__)
    assert {item["name"] for item in api} == expected
    for item in api:
        assert (ROOT / item["source"]).is_file()
        for locale in ("en", "zh"):
            text = (reference / locale / item["page"]).read_text()
            assert item["stability"] in text
            assert item["signature"] in text


def test_schemas_and_examples(reference):
    data = reference / "data"
    schemas = {p.stem: json.loads(p.read_text()) for p in (data / "schemas").glob("*.json")}
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)
    validate_config = Draft202012Validator(schemas["RunConfig"])
    validate_config.validate(sdk.RunConfig().to_dict())
    validate_config.validate(json.loads((ROOT / "examples/quickstart/franka.json").read_text()))
    tools = json.loads((data / "tools.json").read_text())
    assert {tool["name"] for tool in tools} == {tool.name for tool in sdk.Rigo().registry.tools()}
    assert len(tools) == 20
    for tool in tools:
        name = tool["name"]
        args = tool["example"]
        Draft202012Validator(schemas[f"tool-{name}"]).validate(args)
        proposal = sdk.propose(name, **args)
        Draft202012Validator(schemas["Proposal"]).validate(proposal)
        call = {**proposal, "request_id": "demo-request", "observation_id": "demo-view"}
        Draft202012Validator(schemas["ToolCall"]).validate(call)
        for locale in ("en", "zh"):
            assert (reference / locale / "reference/tools" / f"{name}.md").is_file()
    receipt = {
        "status": "ok",
        "observation_id": "obs-1",
        "execution": {"controls": 1, "stop": "complete"},
        "verification": {"verdict": "inconclusive", "checks": []},
        "claims": [],
    }
    validator = Draft202012Validator(schemas["ToolReceipt"])
    validator.validate(receipt)
    assert not validator.is_valid({**receipt, "execution": {"controls": -1, "stop": "complete"}})
