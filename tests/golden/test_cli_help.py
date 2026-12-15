"""Preserve Rigo command flags and help ordering across the CLI split."""

import pytest

from alpha_agent.cli import main


COMMANDS = (
    "",
    "eval",
    "collect",
    "serve-mcp",
    "provision",
    "qualify",
    "live",
    "matrix",
    "matrix-report",
    "train",
    "prepare-data",
    "training-report",
    "external",
    "console",
    "inspect",
    "validate-bundle",
    "resimulate",
    "export",
    "play",
    "model-serve",
    "household",
    "doctor",
    "plugins",
    "plugin-worker",
)


def test_cli_help_golden(capsys, monkeypatch, golden):
    monkeypatch.setenv("COLUMNS", "80")
    help_text = {}
    for command in COMMANDS:
        with pytest.raises(SystemExit) as error:
            main(["rigo", *([command] if command else []), "--help"])
        assert error.value.code == 0
        stdout, stderr = capsys.readouterr()
        assert not stderr
        help_text[command or "rigo"] = stdout
    golden("cli_help", help_text)
