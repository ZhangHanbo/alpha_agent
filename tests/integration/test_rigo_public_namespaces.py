"""Exercise public compatibility paths through the CLI and worker boundaries."""

from importlib import import_module
from importlib.resources import files
import json
from pathlib import Path
import subprocess
import sys

import pytest

from alpha_agent.cli import main
from alpha_agent.harness.cli import HarnessWrapper
from alpha_agent.rigo.app import legacy
from alpha_agent.rigo.core.errors import RemoteError
from alpha_agent.rigo.runtime.worker import open_worker


@pytest.mark.parametrize(
    ("old", "canonical"),
    [
        ("rigo.tools", "rigo.runtime.tools"),
        ("rigo.tools.providers.sam3", "rigo.runtime.tools.providers.sam3"),
        ("rigo.verify.workspace", "rigo.runtime.verify.workspace"),
        ("rigo.belief", "rigo.runtime.belief"),
        ("rigo.cli.run", "rigo.interfaces.cli.run"),
        ("rigo.console.server.replay", "rigo.interfaces.console.server.replay"),
        ("rigo.transports.mcp.http", "rigo.interfaces.transports.mcp.http"),
        ("rigo.transports.model.client", "rigo.interfaces.transports.model.client"),
        ("rigo.eval.household", "rigo.experiments.household.cases"),
        ("rigo.eval.household_report", "rigo.experiments.household.report"),
        ("rigo.learn.household_sources", "rigo.experiments.household.sources"),
        ("harness.rpent", "integrations.rpent"),
    ],
)
def test_moved_public_modules_preserve_identity(old, canonical):
    assert import_module(f"alpha_agent.{old}") is import_module(f"alpha_agent.{canonical}")


def test_relocated_compatibility_names_are_not_directories():
    package = files("alpha_agent.rigo")
    assert not any(
        package.joinpath(name).is_dir() for name in ("belief", "cli", "console", "tools", "transports", "verify")
    )
    console = files("alpha_agent.rigo.console")
    assert console.joinpath("static", "index.html").is_file()


@pytest.mark.parametrize("old_first", [True, False])
def test_relocated_imports_work_in_a_fresh_interpreter(old_first):
    script = """
from importlib import import_module, reload
from importlib.util import find_spec
import sys

import alpha_agent.rigo as rigo
from alpha_agent.rigo.cli import main

assert callable(main)
assert not {"mcp", "starlette", "uvicorn", "torch", "transformers", "rpent"}.intersection(sys.modules)
for old, current in (
    ("tools.providers.sam3", "runtime.tools.providers.sam3"),
    ("verify.workspace", "runtime.verify.workspace"),
    ("console.server.replay", "interfaces.console.server.replay"),
    ("transports.mcp.http", "interfaces.transports.mcp.http"),
):
    names = (old, current) if sys.argv[1] == "True" else (current, old)
    left, right = (import_module("alpha_agent.rigo." + name) for name in names)
    assert left is right
    assert left.__spec__.name == "alpha_agent.rigo." + current
assert find_spec("alpha_agent.rigo.tools.providers.nonexistent_module") is None
before = tuple(sys.meta_path)
reload(rigo)
assert tuple(sys.meta_path) == before
"""
    subprocess.run([sys.executable, "-c", script, str(old_first)], check=True, timeout=15)


@pytest.mark.parametrize("module", ["rigo.tools.providers.sam3", "rigo.runtime.tools.providers.sam3"])
def test_sam3_worker_resolves_both_module_names(tmp_path, module):
    checkpoint = tmp_path / "missing.safetensors"
    config = {"source_root": str(tmp_path), "checkpoint": str(checkpoint), "runtime_python": sys.executable}

    with pytest.raises(RemoteError) as caught, open_worker(f"alpha_agent.{module}", config):
        pytest.fail("The worker unexpectedly opened without a SAM3 checkpoint")

    assert caught.value.method == "build"
    assert caught.value.remote_type == "FileNotFoundError"
    assert caught.value.remote_message == f"Missing SAM3 checkpoint: {checkpoint}"


@pytest.mark.parametrize(("paired_status", "exit_code"), [("completed", 0), ("incomplete", 1)])
def test_legacy_report_preserves_flags_and_paired_exit_status(monkeypatch, tmp_path, capsys, paired_status, exit_code):
    run, comparison, output = (tmp_path / name for name in ("run", "comparison", "report.json"))
    summary = {"status": "completed", "paired": {"status": paired_status}}

    def report(run_path, compare_path, *, strict):
        assert (run_path, compare_path, strict) == (run, comparison, True)
        return summary

    monkeypatch.setattr(legacy, "report", report)
    args = ["agent", "report", str(run), "--compare", str(comparison), "--strict", "--output", str(output)]
    assert main(args) == exit_code
    captured = capsys.readouterr()
    assert json.loads(captured.out) == json.loads(output.read_text()) == summary
    assert captured.err == ""


@pytest.mark.parametrize("complete", [True, False])
def test_harness_cli_preserves_overrides_output_and_exit_status(monkeypatch, tmp_path, capsys, complete):
    monkeypatch.chdir(tmp_path)
    outcome = {"case_id": "fixture", "complete": complete}
    if not complete:
        outcome["error"] = "fixture failure"
    summary = {"complete": complete, "method_cases": [outcome]}

    def run(_self, config, *, output, overrides):
        assert (config, output) == (Path("harness.json"), Path("run"))
        assert overrides == {
            "agent": tmp_path / "agent.json",
            "tools": tmp_path / "tools.json",
            "partition": "final",
            "case_ids": ["fixture", "second"],
            "smoke": True,
        }
        return summary

    monkeypatch.setattr(HarnessWrapper, "run", run)
    args = [
        "harness",
        "run",
        "--config",
        "harness.json",
        "--agent",
        "agent.json",
        "--tools",
        "tools.json",
        "--split",
        "final",
        "--case-id",
        "fixture",
        "--case-id",
        "second",
        "--smoke",
        "--output",
        "run",
    ]
    assert main(args) == int(not complete)
    captured = capsys.readouterr()
    assert json.loads(captured.out) == summary
    assert captured.err == ("" if complete else "harness: fixture: fixture failure\n")
