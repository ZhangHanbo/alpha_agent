"""Build the distribution and trusted examples, then exercise them outside the checkout."""

from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
KINDS = ("agent", "model", "harness", "task")
DEPLOY = ("envs/provision_libero.sh", "rigo/remote-models.example.json")


def build(temp, project, package):
    # Exclude cached build trees and egg-info. Otherwise a deleted module can survive a rebuild.
    source = temp / "sources" / package
    source.mkdir(parents=True)
    for name in ["pyproject.toml", "README.md", "LICENSE"]:
        if (project / name).is_file():
            shutil.copyfile(project / name, source / name)
    if package == "alpha_agent":
        for name in DEPLOY:
            target = source / "deploy" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(project / "deploy" / name, target)
    shutil.copytree(
        project / package, source / package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    )
    target = temp / "wheels" / package
    subprocess.run(
        ["uv", "build", "--python", sys.executable, "--no-build-logs", "--wheel", "--out-dir", target, source],
        check=True,
        cwd=temp,
    )
    (wheel,) = target.glob("*.whl")
    expected = {
        path.relative_to(source).as_posix()
        for path in (source / package).rglob("*")
        if path.is_file() and (path.suffix in {".py", ".json", ".jsonl", ".typed"} or "static" in path.parts)
    }
    with ZipFile(wheel) as archive:
        actual = {name for name in archive.namelist() if ".dist-info/" not in name}
        if package == "alpha_agent":
            for name in DEPLOY:
                (member,) = [path for path in actual if path.endswith(f".data/data/share/alpha-agent/{name}")]
                assert archive.read(member) == (source / "deploy" / name).read_bytes()
                actual.remove(member)
        if expected != actual:
            raise ValueError(
                f"{package} wheel missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
            )
        for name in actual:
            if archive.read(name) != (source / name).read_bytes():
                raise ValueError(f"Stale wheel content in {name}")
    return wheel


def check_example(sdk, example, contract, entry, settings):
    # Only run these repository fixtures, in a separate interpreter without the host or site packages.
    sys.path.extend([sdk, example])
    import alpha_agent_sdk

    assert alpha_agent_sdk.CONTRACT == contract
    module, name = entry.split(":")
    plugin = getattr(import_module(module), name)(settings=json.loads(settings), seed=7)
    view = {
        "embodiment": {"cameras": ["base_0_rgb", "wrist"]},
        "observation": {"id": "obs-0", "instruction": "Inspect"},
    }
    camera = "wrist" if module == "lab_model" else "base_0_rgb"
    assert plugin.act(view, lambda prompt: "wrist") == {"tool": "focus_view", "args": {"camera": camera}}


def check_installed(sdk, *examples):
    import alpha_agent.rigo
    from alpha_agent.rigo.app.evaluation import select_cases
    from alpha_agent.rigo.app.operations import provision
    from alpha_agent.rigo.app.plugins.catalog import inspect_wheel
    from alpha_agent.rigo.app.plugins.tasks import task_config
    from alpha_agent.rigo.backends.alphagym.common import ALPHAGYM_REVISION
    from alpha_agent.rigo.contracts.plugins import CONTRACT

    installed = Path(alpha_agent.rigo.__file__).resolve().parent
    assert installed.is_relative_to(Path(sys.prefix).resolve()), f"Imported outside the clean venv at {installed}"
    for alias, canonical in {
        "cli": "interfaces.cli",
        "console": "interfaces.console",
        "tools": "runtime.tools",
    }.items():
        assert import_module(f"alpha_agent.rigo.{alias}") is import_module(f"alpha_agent.rigo.{canonical}")
    assert (installed / "interfaces/console/static/index.html").read_text()
    with patch("subprocess.run") as launch:
        provision("libero")
        command, script, output = launch.call_args.args[0]
        assert command == "bash" and Path(output) == Path.cwd() / "outputs"
        assert Path(script).resolve().is_relative_to(Path(sys.prefix).resolve())
    subprocess.run(["bash", "-n", script], check=True)
    assert json.loads((Path(sys.prefix) / "share/alpha-agent/rigo/remote-models.example.json").read_text())["models"]
    configs = installed / "configs"
    for path in configs.glob("alphagym*.json"):
        simulator = json.loads(path.read_text())["simulator"]
        if "task" in simulator:
            assert simulator["source_commit"] == ALPHAGYM_REVISION, path

    for kind, wheel in zip(KINDS, examples, strict=True):
        package = inspect_wheel(wheel)
        spec = package.spec
        assert (spec.id, spec.kind, spec.contract) == (f"lab.{kind}", kind, CONTRACT)
        if kind == "task":
            base = json.loads((configs / f"{spec.base_task}.json").read_text())
            task = task_config(package, base)
            for case in spec.cases:
                (row,) = select_cases(task, case.partition, selected=[case.id])
                assert row["source_case_id"] == case.source_id
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    SCRIPT,
                    "example",
                    sdk,
                    wheel,
                    CONTRACT,
                    package.entry,
                    json.dumps(spec.options({})),
                ],
                check=True,
                timeout=10,
            )
        assert package.entry.split(":")[0] not in sys.modules


def verify(temp):
    host = build(temp, ROOT, "alpha_agent")
    sdk = build(temp, ROOT / "sdk", "alpha_agent_sdk")
    examples = [build(temp, ROOT / "examples/plugins" / kind, f"lab_{kind}") for kind in KINDS]
    env = temp / "venv"
    python = env / "bin/python"
    subprocess.run(["uv", "venv", "--python", sys.executable, env], cwd=temp, check=True)
    subprocess.run(["uv", "pip", "install", "--python", python, host], cwd=temp, check=True)
    for cli in ["alpha-agent", "rigo"]:
        subprocess.run([env / "bin" / cli, "--help"], cwd=temp, check=True, stdout=subprocess.DEVNULL)
    for kind, wheel in zip(KINDS, examples, strict=True):
        result = subprocess.check_output([env / "bin/rigo", "plugins", "validate", wheel], cwd=temp)
        assert json.loads(result)["id"] == f"lab.{kind}"
    subprocess.run(["uv", "pip", "install", "--python", python, f"{host}[console]"], cwd=temp, check=True)
    subprocess.run([python, "-I", SCRIPT, "installed", sdk, *examples], cwd=temp, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["example"]:
        check_example(*sys.argv[2:])
    elif sys.argv[1:2] == ["installed"]:
        check_installed(*sys.argv[2:])
    else:
        for key in ["PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"]:
            os.environ.pop(key, None)
        with TemporaryDirectory(prefix="alpha-agent-wheel-") as directory:
            verify(Path(directory))
        print("Verified host, SDK, and four extension wheels")
