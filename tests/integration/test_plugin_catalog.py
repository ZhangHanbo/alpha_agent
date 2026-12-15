"""The CLI and authenticated console must agree about every package before execution."""

import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import pytest
from starlette.testclient import TestClient

from alpha_agent.rigo.app.launch import LaunchCatalog
from alpha_agent.rigo.app.plugins import PluginCatalog
from alpha_agent.rigo.app.plugins.catalog import inspect_wheel
from alpha_agent.rigo.app.plugins.tasks import task_config
from alpha_agent.rigo.app.plugins.transport import command, sandbox_command
from alpha_agent.rigo.contracts.plugins import PluginWorker
from alpha_agent.rigo.interfaces.cli import main
from alpha_agent.rigo.interfaces.console import create_app
from tests.unit.test_rigo_plugin_examples import _example_wheel


ROOT = Path(__file__).resolve().parents[2]
RELAY = ROOT / "alpha_agent/rigo/configs/alphagym_relay_v2.json"


@pytest.fixture
def local(tmp_path):
    path = tmp_path / "local.json"
    path.write_text(
        json.dumps(
            {
                "alphagym_root": str(tmp_path),
                "alphagym_python": sys.executable,
                "plugin_worker": {"directory": "packages", "ssh_host": "trusted-lab"},
                "api_models": {
                    "api": {"base_url": "https://example.test", "model": "fixture", "key_env": "DEMO_SECRET"}
                },
            }
        )
    )
    return path


def _enable(local, package):
    catalog = PluginCatalog(local)
    catalog.install(package.path)
    catalog.set_enabled({"id": package.spec.id, "digest": package.digest, "enabled": True})


def _replace_manifest(package, destination, **overrides):
    with ZipFile(package.path) as source, ZipFile(destination, "w") as target:
        for key in source.namelist():
            value = source.read(key)
            if key.endswith("rigo.json"):
                value = json.dumps({**json.loads(value), **overrides}).encode()
            if key.endswith(".py"):
                value = b"raise RuntimeError('never import during discovery')"
            target.writestr(key, value)
    return destination


def test_digest_is_the_unit_of_approval_and_duplicates_are_ambiguous(tmp_path, local):
    package = _example_wheel(tmp_path, "agent")
    _enable(local, package)
    before = PluginCatalog(local).require("lab.agent")
    changed = _replace_manifest(package, tmp_path / "changed.whl", label="New revision")
    catalog = PluginCatalog(local)
    after = catalog.install(changed)
    assert after["digest"] != before.digest
    with pytest.raises(ValueError, match="changed"):
        before.content()
    with pytest.raises(ValueError, match="changed"):
        PluginCatalog(local).require("lab.agent")
    with pytest.raises(ValueError, match="changed"):
        catalog.set_enabled({"id": "lab.agent", "enabled": True, "digest": before.digest})
    catalog.set_enabled({"id": "lab.agent", "enabled": True, "digest": after["digest"]})
    assert PluginCatalog(local).require("lab.agent").spec.label == "New revision"
    shutil.copyfile(changed, tmp_path / "packages" / "duplicate.whl")
    inventory = PluginCatalog(local).inventory()
    assert not inventory["plugins"] and "Duplicate plugin ID" in inventory["errors"][0]


@pytest.mark.parametrize(
    "invalid",
    [
        {"contract": "rigo.plugin/v2"},
        {"id": "different.agent"},
        {"permissions": ["observation", "filesystem"]},
        {"tools": ["focus_view", "focus_view"]},
        {"settings": {"k": {"label": "K", "type": "integer", "default": True}}},
        {"base_task": "unexpected"},
        {"entrypoint": "extra"},
    ],
)
def test_invalid_package_metadata_rejected(tmp_path, invalid):
    package = _example_wheel(tmp_path, "agent")
    bad = _replace_manifest(package, tmp_path / "bad.whl", **invalid)
    with pytest.raises(ValueError, match="Invalid plugin wheel"):
        inspect_wheel(bad)


def test_task_package_cannot_relabel_a_holdout_or_invent_source_cases(tmp_path):
    package = _example_wheel(tmp_path, "task")
    case = package.spec.cases[0]
    for source in ({"id": case.source_id, "split": "final"}, {"id": "unrelated"}):
        with pytest.raises(ValueError, match="Unsupported base partition|Unknown source case"):
            task_config(package, {"backend": "alphagym", "cases": [source]})


def test_cli_round_trip_and_console_export(tmp_path, local, capsys):
    def cli(*args):
        assert main(["--local", str(local), *map(str, args)]) == 0
        return json.loads(capsys.readouterr().out)

    for kind in ("agent", "task", "model"):
        package = _example_wheel(tmp_path, kind)
        checked = cli("plugins", "validate", package.path)
        installed = cli("plugins", "install", package.path)
        assert checked["digest"] == installed["digest"]
        cli("plugins", "enable", installed["id"], checked["digest"])
    assert len(cli("plugins", "list")["plugins"]) == 3
    assert cli("doctor", "--config", RELAY)["ready"]
    output = tmp_path / "run"
    plan = cli(
        "eval", "--config", RELAY, "--plugin", "lab.agent", "--task-plugin", "lab.task", "--output", output, "--dry-run"
    )
    assert not output.exists()
    (row,) = plan["episodes"]
    assert row["case_id"] == "relay-example" and row["settings"]["camera"] == "base_0_rgb"
    launch = LaunchCatalog(local_config=local)
    selection = launch.resolve(
        {
            "environment": "alphagym",
            "task": "lab.task",
            "method": "lab.agent",
            "case_id": "relay-example",
            "mode": "bounded_auto",
        }
    )
    exported = tmp_path / "export.json"
    exported.write_text(json.dumps(selection.export_config()))
    assert cli("eval", "--config", exported, "--dry-run") == plan
    model_plan = cli("eval", "--config", RELAY, "--plugin", "lab.model", "--profile", "api", "--smoke", "--dry-run")
    assert model_plan["episodes"][0]["profile"] == "api"
    assert "DEMO_SECRET" not in json.dumps(model_plan)
    with pytest.raises(ValueError, match="inference profile"):
        cli("eval", "--config", RELAY, "--plugin", "lab.model", "--profile", "unknown", "--dry-run")
    with pytest.raises(ValueError, match="required"):
        cli("eval", "--config", RELAY)
    cli("plugins", "disable", "lab.task", row["extensions"]["digest"])
    with pytest.raises(ValueError, match="disabled"):
        cli("eval", "--config", exported, "--dry-run")


def test_authenticated_console_catalog_and_atomic_experiment_validation(local, tmp_path):
    package = _example_wheel(tmp_path, "agent")
    PluginCatalog(local).install(package.path)
    preset = tmp_path / "example.json"
    config = {"backend": "alphagym", "cases": [{"id": "demo"}, {"id": "sealed", "split": "final"}]}
    preset.write_text(json.dumps(config))
    runs = tmp_path / "runs"
    app = create_app(runs, token="token", config_paths=[preset], local_config=local)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/plugins").status_code == 403
        client.headers.update({"Authorization": "Bearer token"})
        (row,) = client.get("/api/plugins").json()["plugins"]
        assert row["tools"] == ["focus_view"] and row["available"] and not row["enabled"]
        enable = {"id": row["id"], "enabled": True, "digest": row["digest"]}
        url = "/api/plugins/enable"
        assert client.post(url, json={**enable, "enabled": "false"}).status_code == 400
        assert client.post(url, json={**enable, "digest": "0" * 64}).status_code == 400
        assert client.post(url, json=enable).json()["plugins"][0]["enabled"]
        item = {
            "environment": "alphagym",
            "task": "example",
            "case_id": "demo",
            "method": "lab.agent",
            "mode": "bounded_auto",
            "budgets": {"max_calls": 12},
        }
        preview = client.post("/api/experiments/preview", json={"selections": [item, item]}).json()
        assert preview["count"] == 2 and preview["totals"]["max_calls"] == 24
        start = "/api/experiments/start"
        for invalid in (
            {"mode": "supervised"},
            {"step_mode": True},
            {"method": "manual"},
            {"method": "codex"},
            {"digest": "0" * 64},
            {"case_id": "unknown"},
            {"settings": {"other": True}},
        ):
            assert client.post(start, json={"selections": [item, {**item, **invalid}]}).status_code == 400
        assert client.post(start, json={"selections": [item] * 65}).status_code == 400
        preset.write_text(json.dumps({**config, "runtime": {"max_controls": 5}}))
        assert client.post(start, json={"selections": [item, item], "revision": preview["revision"]}).status_code == 409
        preset.write_text(json.dumps({**config, "tools": {"exclude": ["focus_view"]}}))
        assert client.post(start, json={"selections": [item]}).status_code == 400
        assert client.get("/api/experiments").json() == []
        assert not runs.exists()
        for fields in (
            {"config": "example", "driver": "oracle"},
            {"task": "example", "method": "oracle", "environment": "alphagym"},
        ):
            holdout = {**fields, "split": "final", "case_id": "sealed"}
            assert client.post("/api/config/resolve", json=holdout).status_code == 400


def test_linux_worker_has_no_unsandboxed_fallback(monkeypatch):
    worker = PluginWorker(directory="plugins", ssh_host="trusted-lab")
    ssh = command(worker)
    assert ssh[-4:] == ["--", "trusted-lab", "rigo", "plugin-worker"]
    assert "StrictHostKeyChecking=yes" in ssh and "ForwardAgent=no" in ssh
    with pytest.raises(ValueError):
        PluginWorker(directory="plugins", ssh_host="-option")
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="Linux"):
        sandbox_command()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("RIGO_PLUGIN_IMAGE", "example:latest")
    with pytest.raises(RuntimeError, match="image"):
        sandbox_command()
    monkeypatch.setenv("RIGO_PLUGIN_IMAGE", "sha256:" + "c" * 64)
    args = sandbox_command()
    assert {"--network=none", "--runtime=runsc", "--read-only", "--cap-drop=ALL", "--pull=never"} <= set(args)
    assert {"--pids-limit=128", "--ulimit=nproc=24:24", "--ulimit=nofile=64:64"} <= set(args)
    assert not {"-v", "--mount", "--privileged", "--env"} & set(args)


@pytest.mark.parametrize(
    "command", [["eval"], ["serve-mcp", "--case-id", "test"], ["external", "codex", "--case-id", "test"]]
)
def test_headless_execution_cannot_ignore_an_approval_requirement(local, tmp_path, command):
    preset = tmp_path / "guarded.json"
    preset.write_text(json.dumps({"backend": "alphagym", "cases": [{"id": "test"}], "step_mode": True}))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Step approvals"):
        main(["--local", str(local), *command, "--config", str(preset), "--output", str(output)])
    assert not output.exists()


def test_misconfigured_extensions_do_not_hide_built_in_tasks(local):
    config = json.loads(local.read_text())
    config["plugin_worker"]["ssh_host"] = "-invalid"
    local.write_text(json.dumps(config))
    assert PluginCatalog(local).inventory()["errors"]
    rows = LaunchCatalog(local_config=local).cases("alphagym_relay_v2", "development")
    assert "oracle" in rows[0]["methods"]


def test_ssh_config_is_host_owned_and_resolved_from_local_file(local, tmp_path):
    settings = json.loads(local.read_text())
    settings["plugin_worker"]["ssh_config"] = "worker config"
    local.write_text(json.dumps(settings))
    worker = PluginCatalog(local).worker
    with pytest.raises(ValueError, match="Missing SSH"):
        command(worker)
    profile = tmp_path / "worker config"
    profile.write_text("Host trusted-lab\n  HostName localhost\n")
    args = command(worker)
    assert args[:5] == ["ssh", "-F", str(profile), "-S", "none"]
    assert "StrictHostKeyChecking=yes" in args and "ForwardAgent=no" in args
    with pytest.raises(ValueError, match="host alias"):
        PluginWorker(directory="packages", ssh_config=str(profile))
