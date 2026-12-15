"""Provision a simulator runtime and persist a reliability qualification card."""

from importlib.metadata import files
from pathlib import Path
import subprocess

from ..core.jsonio import read_json, write_new_json
from ..runtime.tools.reliability import build_reliability_card


def provision(name):
    if name != "libero":
        raise ValueError(f"Unknown worker {name!r}")
    script = Path("envs") / f"provision_{name}.sh"
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "pyproject.toml").is_file() and (checkout / "deploy" / script).is_file():
        path = checkout / "deploy" / script
        output = checkout / "outputs"
    else:
        # Resolve the distribution's recorded path, including virtualenv and user installations.
        member = next((item for item in files("alpha-agent") or () if item.match(f"share/alpha-agent/{script}")), None)
        if member is None:
            raise FileNotFoundError(f"Missing provisioning script {script}")
        path = member.locate()
        output = Path.cwd() / "outputs"
    return subprocess.run(["bash", str(path), str(output)], check=False).returncode


def qualify(samples, output):
    card = build_reliability_card(**read_json(samples))
    write_new_json(output, card)
