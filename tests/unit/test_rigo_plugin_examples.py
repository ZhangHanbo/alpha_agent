"""Check the checked-in templates offline, without installing packages into the host."""

import json
from pathlib import Path
import subprocess
import sys
import tomllib
from zipfile import ZipFile

import pytest

from alpha_agent.rigo.app.config import load_config
from alpha_agent.rigo.app.evaluation import select_cases
from alpha_agent.rigo.app.plugins.catalog import inspect_wheel
from alpha_agent.rigo.contracts.plugins import GROUP


ROOT = Path(__file__).resolve().parents[2]


def _example_wheel(tmp_path, kind):
    # CI has no wheel builder dependency. Mirror only the package data and entry points
    # declared by each fixture, keeping both installation and network access unnecessary.
    source = ROOT / "examples" / "plugins" / kind
    config = tomllib.loads((source / "pyproject.toml").read_text())
    project = config["project"]
    assert not project.get("dependencies")
    (entry,) = project["entry-points"][GROUP].items()
    name, target = entry
    metadata = f"{project['name'].replace('-', '_')}-{project['version']}.dist-info"
    wheel = tmp_path / f"{kind}.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{metadata}/METADATA", f"Name: {project['name']}\nVersion: {project['version']}\n")
        archive.writestr(f"{metadata}/entry_points.txt", f"[{GROUP}]\n{name} = {target}\n")
        build = config["tool"]["setuptools"]
        for module in build["packages"]:
            for item in ["__init__.py", *build["package-data"][module]]:
                archive.write(source / module / item, f"{module}/{item}")
    package = inspect_wheel(wheel)
    assert package.spec.id == f"lab.{kind}" and package.spec.kind == kind
    return package


def test_example_task_preserves_the_native_partition(tmp_path):
    task = _example_wheel(tmp_path, "task").spec
    config = load_config(
        ROOT / f"alpha_agent/rigo/configs/{task.base_task}.json", local=ROOT / "rigo.local.example.json"
    )
    for case in task.cases:
        (native,) = select_cases(config.execution_dict(), case.partition, selected=[case.source_id])
        assert native["partition"] == case.partition and native["id"] == case.source_id


@pytest.mark.parametrize("kind", ["agent", "model", "harness"])
def test_trusted_examples_propose_bounded_camera_choices_in_a_clean_interpreter(tmp_path, kind):
    package = _example_wheel(tmp_path, kind)
    # Test only the repository's own example code, in an interpreter with no host package installed.
    program = """
import json, sys
from importlib import import_module
sys.path.extend(sys.argv[1:3])
module, factory = sys.argv[3].split(":")
plugin = getattr(import_module(module), factory)(settings=json.loads(sys.argv[4]), seed=7)
view = {"embodiment": {"cameras": ["base_0_rgb", "wrist"]}, "observation": {"id": "obs-0", "instruction": "Inspect"}}
prompts, calls = [], []
def infer(prompt):
    prompts.append(prompt)
    return "wrist"
for _ in range(4):
    decision = plugin.act(view, infer)
    if decision is None:
        break
    calls.append(decision)
    view["last_receipt"] = {"status": "ok"}
else:
    raise AssertionError("Example did not finish")
print(json.dumps([calls, prompts]))
"""
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            program,
            ROOT / "sdk",
            package.path,
            package.entry,
            json.dumps(package.spec.options({})),
        ],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=10,
        text=True,
    )
    calls, prompts = json.loads(process.stdout)
    cameras = {"agent": ["base_0_rgb"], "model": ["wrist"], "harness": ["base_0_rgb", "wrist"]}[kind]
    assert calls == [{"tool": "focus_view", "args": {"camera": name}} for name in cameras]
    assert len(prompts) == int(kind == "model")
    if prompts:
        assert "Inspect" in prompts[0]
