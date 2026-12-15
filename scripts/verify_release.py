"""Verify a Rigo release with only CPython. Install and exercise it outside the source checkout."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import venv


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(root, expected=None):
    """Check a closed inventory, including the verifier and the manifest itself."""
    checksums = root / "SHA256SUMS"
    if expected:
        require(digest(checksums) == expected, "SHA256SUMS differs from the trusted release digest")
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Unexpected symbolic link")
        if path.is_file() and path != checksums:
            files[path.relative_to(root).as_posix()] = digest(path)
    actual = "".join(f"{value}  {path}\n" for path, value in sorted(files.items()))
    require(checksums.read_text() == actual, "Release inventory or checksum mismatch")
    manifest = json.loads((root / "MANIFEST.json").read_text())
    require(manifest["schema"] == "rigo.release/v1", "Unsupported release schema")
    files.pop("MANIFEST.json")
    require(files == manifest["files"], "Manifest inventory mismatch")
    return manifest


def verify_components(root, manifest):
    compatibility = json.loads((root / "compatibility.json").read_text())
    target = f"{platform.system().lower()}-{platform.machine()}-cp{sys.version_info.major}{sys.version_info.minor}"
    require(
        sys.implementation.name == "cpython" and target == compatibility["target"] == manifest["target"],
        f"This interpreter needs a {target} release",
    )
    specs = tomllib.loads((root / "release/components.toml").read_text())["components"]
    require(not any((root / "release/patches").rglob("*.patch")), "Obsolete release patches")
    components = manifest["components"]
    require(set(specs) == set(components) == set(compatibility["components"]), "Release components differ")
    require(manifest["development"] or manifest["git_delta_sha256"] is None, "Dirty production release")
    host = components["alpha-agent"]["identity"]["commit"]
    require(re.fullmatch("[0-9a-f]{40}", host), "Expected full host commit")
    for name, spec in specs.items():
        item = components[name]
        identity = item["identity"]
        host_source = name in {"alpha-agent", "alpha-agent-sdk"}
        pattern = "checkout" if host_source else "[0-9a-f]{40}"
        require(re.fullmatch(pattern, spec["commit"]), f"Invalid commit pin for {name}")
        commit = host if host_source else spec["commit"]
        require(identity["name"] == name and identity["commit"] == commit, f"{name} commit mismatch")
        require(identity["version"] == spec["version"] == compatibility["components"][name], f"{name} version mismatch")
        require(item["module"] == spec["module"], f"{name} module mismatch")
        require(manifest["files"]["wheelhouse/" + item["wheel"]] == identity["wheel_sha256"], f"{name} wheel mismatch")
        require(
            (manifest["development"] and host_source) or item["delta_sha256"] is None,
            f"{name} contains uncommitted changes",
        )
        require(
            "patch_sha256" not in spec and "patch_sha256" not in item, f"{name} contains an obsolete source patch pin"
        )
    return compatibility


# Execute in the new environment under -I. The checksum verifier above never imports the project.
INSTALLED = """
from importlib import metadata, util
from pathlib import Path
import json, sys
from alpha_agent.rigo.core.installed import _verified_files, installed_alphagym_identity
from alpha_agent.rigo.evaluation import run_development, run_experiment
from alpha_agent_sdk import HarnessRegistry, ExperimentConfig, Rigo
from alpha_agent.rigo.contracts.harness import DEFAULT_HARNESS
from alpha_agent.rigo.evaluation.adapters import METHODS
from cap_harness.hosted.cap_backend import CAPTools
from hive.learned import LearnedPolicySpec
assert callable(HarnessRegistry.develop)
assert DEFAULT_HARNESS == "cap" and DEFAULT_HARNESS in METHODS
assert "agentic_libero" not in METHODS
components = json.loads(Path(sys.argv[1]).read_text())["components"]
for name, item in components.items():
    expected = item["identity"]
    module = item["module"]
    dist = metadata.distribution(name)
    if not Path(util.find_spec(module).origin).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError(f"{name} imported from outside the clean interpreter")
    if dist.version != expected["version"] or _verified_files(dist, module) != expected["files_sha256"]:
        raise ValueError(f"{name} installed file hash or version mismatch")
if installed_alphagym_identity() != components["alpha-gym"]["identity"]:
    raise ValueError("Installed host and environment pins differ")
print("Verified all six installed distributions")
"""


def smoke(root, temp, sdk_version):
    venv.EnvBuilder(with_pip=True).create(temp / "venv")
    python = temp / "venv/bin/python"
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update(
        HOME=str(temp),
        PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INDEX="1",
        PYTHONNOUSERSITE="1",
    )
    env["PATH"] = str(python.parent) + os.pathsep + os.defpath

    def run(*command):
        subprocess.run([python, "-I", *command], cwd=temp, env=env, check=True)

    run(
        "-m",
        "pip",
        "--isolated",
        "install",
        "--no-index",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--find-links",
        root / "wheelhouse",
        f"alpha-agent-sdk[host]=={sdk_version}",
        "-q",
    )
    run("-m", "pip", "check")
    run("-c", INSTALLED, root / "MANIFEST.json")
    shutil.copytree(root / "examples", temp / "examples")
    run("examples/quickstart/smoke.py", "--output", temp / "result")
    report = json.loads((temp / "result/report.json").read_text())
    require(all(report.get(field) is True for field in ("parity", "manual", "bundle_valid")), "Smoke evidence missing")
    run("examples/evaluation/paired.py", "--output", temp / "paired")
    score = temp / "paired/score"
    experiment = json.loads((score / "report.json").read_text())
    rows = experiment["episodes"]
    require(experiment["paired_count"] == 1 and [row["revisions"] for row in rows] == [0, 1], "Unpaired trial")
    require(
        all(row["calls"] and row["controls"] and type(row["task_success"]) is bool for row in rows),
        "Missing native evidence",
    )
    run(
        "-c",
        """
from alpha_agent_sdk import Rigo
from pathlib import Path
import sys
host = Rigo()
trials = sorted(Path(sys.argv[1]).glob("*/*"))
assert len(trials) == 2
for index, trial in enumerate(trials):
    assert host.validate(trial).valid
    assert Path(host.replay(trial, output=Path(f"trial-{index}.html")).output).is_file()
""",
        score / "trials",
    )
    report["evaluation"] = {
        "paired_count": experiment["paired_count"],
        "replayed_trials": 2,
        "episodes": [
            {key: row[key] for key in ("episode_id", "revisions", "calls", "controls", "task_success")} for row in rows
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--sha256", help="SHA-256 of SHA256SUMS from a separate trusted channel")
    parser.add_argument("--checksums-only", action="store_true", help="Skip clean installation and simulation")
    parser.add_argument("--report", type=Path, help="Write evidence to a new file outside the checked release")
    args = parser.parse_args()
    root = args.release.resolve()
    if args.report and (args.report.exists() or args.report.resolve().is_relative_to(root)):
        parser.error("Choose a new report path outside the release")
    manifest = verify_files(root, args.sha256)
    compatibility = verify_components(root, manifest)
    result = {
        "target": manifest["target"],
        "development": manifest["development"],
        "sha256": digest(root / "SHA256SUMS"),
        "clean_install_and_smoke": not args.checksums_only,
    }
    if not args.checksums_only:
        with tempfile.TemporaryDirectory(prefix="rigo-verify-") as temp:
            result["smoke"] = smoke(root, Path(temp), compatibility["components"]["alpha-agent-sdk"])
        result["installed"] = {name: item["identity"] for name, item in manifest["components"].items()}
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
