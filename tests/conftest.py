"""Shared qualification settings and CI skip policy."""

import os
from pathlib import Path

import pytest


_SIMULATORS = {"alphagym", "alphagym_v2", "libero"}
_SIMULATOR_MARKS = {f"sim_{name}" for name in _SIMULATORS}


def _setting(name, field):
    return os.getenv(f"RIGO_SIM_{name.upper()}_{field}")


def simulator(name):
    """Return one simulator worker config, or explain which settings are missing."""
    root, python = _setting(name, "ROOT"), _setting(name, "PYTHON")
    prefix = f"RIGO_SIM_{name.upper()}"
    if not (root and python):
        pytest.skip(f"{name} simulator requires {prefix}_ROOT and {prefix}_PYTHON")
    source = Path(root).expanduser().absolute()
    worker = Path(python).expanduser().absolute()
    if not source.is_dir() or not worker.is_file() or not os.access(worker, os.X_OK):
        pytest.fail(f"{name} simulator has invalid paths in {prefix}_ROOT or {prefix}_PYTHON", pytrace=False)
    config = {"source_root": str(source), "runtime_python": str(worker)}
    if name == "alphagym_v2":
        if revision := _setting(name, "COMMIT"):
            config["source_commit"] = revision
        if _setting(name, "ALLOW_DIRTY") == "1":
            config["allow_dirty"] = True
    if name == "libero" and (config_root := _setting(name, "CONFIG_ROOT")):
        config["config_root"] = str(Path(config_root).expanduser().absolute())
    return config


@pytest.fixture
def legacy_alphagym():
    return simulator("alphagym")


@pytest.fixture
def alphagym_v2():
    return simulator("alphagym_v2")


@pytest.fixture
def libero_worker_config():
    return simulator("libero")


def pytest_addoption(parser):
    parser.addoption("--fail-on-skip", action="store_true", help="Fail if a selected test is skipped")
    parser.addoption("--update-golden", action="store_true", help="Rewrite Rigo wire-format snapshots")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if any(marker.name in _SIMULATOR_MARKS for marker in item.iter_markers()):
            item.add_marker(pytest.mark.sim)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if exitstatus == pytest.ExitCode.OK and session.config.getoption("--fail-on-skip") and reporter:
        skipped = reporter.stats.get("skipped", ())
        if skipped:
            reporter.write_sep("=", f"{len(skipped)} unexpected skips in the selected tests", red=True)
            for report in skipped:
                reporter.write_line(report.nodeid)
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
