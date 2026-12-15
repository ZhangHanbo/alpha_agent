"""Assemble one native offline Rigo distribution. Never build against an editable checkout."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
EXCLUDED = {".git", ".env", ".venv", "__pycache__", ".DS_Store", "node_modules", "outputs"}
# Keep unrelated work-in-progress in sibling feature trees out of development wheels.
HOST_OVERLAY = (
    "alpha_agent/integrations/harnesses",
    "alpha_agent/integrations/rpent.py",
    "alpha_agent/rigo/recording/bundle.py",
    "alpha_agent/rigo/runtime/tools/bindings.py",
    "alpha_agent/rigo/contracts/harness.py",
    "alpha_agent/rigo/app/harness_access.py",
    "alpha_agent/rigo/app/harnesses.py",
    "alpha_agent/rigo/app/matrix.py",
    "alpha_agent/rigo/app/station_review.py",
    "alpha_agent/rigo/interfaces/console/static/js/pages/deployment.js",
    "alpha_agent/rigo/app/config.py",
    "alpha_agent/rigo/app/episodes.py",
    "alpha_agent/rigo/app/evidence.py",
    "alpha_agent/rigo/app/readiness.py",
    "alpha_agent/rigo/backends/alphagym_env.py",
    "alpha_agent/rigo/backends/libero.py",
    "alpha_agent/rigo/backends/cap.py",
    "alpha_agent/rigo/core/installed.py",
    "alpha_agent/rigo/interfaces/sdk",
    "alpha_agent/rigo/evaluation",
    "alpha_agent/rigo/runtime/observation.py",
    "alpha_agent/rigo/runtime/session",
    "alpha_agent/rigo/runtime/tools/providers/hive_pi.py",
)
INPUTS = {
    "alpha-agent": (
        "alpha_agent",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "deploy/envs/provision_libero.sh",
        "deploy/rigo/remote-models.example.json",
    ),
    "alpha-agent-sdk": ("sdk/alpha_agent_sdk", "sdk/pyproject.toml"),
    "alpha-gym": ("alpha_gym", "pyproject.toml", "README.md"),
    "hive-umi": ("hive", "pyproject.toml", "README.md", "LICENSE", "LICENSE_GEMMA.txt"),
    "cap-harness": (
        "src/cap_harness",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        "scripts/libero_replay",
        "configs",
        ".claude/skills/iterative-debugging",
    ),
    "openpi-client": ("packages/openpi-client", "LICENSE"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def tracked_checkout(repo, pin):
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[a-f0-9]{40}", pin) or head != pin:
        raise ValueError(f"{repo.name} checkout differs from locked revision {pin}")
    return head


def source_delta(repo, inputs, target):
    """Overlay only changed release inputs. Never copy an entire developer workspace."""
    changed = set()
    for args in (("diff", "--name-only", "-z", "HEAD"), ("ls-files", "--others", "--exclude-standard", "-z")):
        changed.update(os.fsdecode(name) for name in git(repo, *args, "--", *inputs).split(b"\0") if name)
    if not changed:
        return None
    if target is None:
        raise ValueError("Dirty release input. Commit changes or explicitly select --development")
    delta = sha256()
    for name in sorted(changed):
        source, dest = repo / name, target / name
        if EXCLUDED.intersection(source.relative_to(repo).parts) or source.is_symlink():
            raise ValueError(f"Unexpected release input {name}")
        if source.exists() and not dest.exists() and source.suffix not in {".py", ".pyi", ".typed", ".toml"}:
            raise ValueError(f"Unexpected new development source {name}")
        if source.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            value = digest(dest)
        else:
            dest.unlink(missing_ok=True)
            value = "deleted"
        delta.update(f"{name}\0{value}\0".encode())
    return delta.hexdigest()


def stage(repo, name, target, pin, development):
    """Use selected blobs at exact commits, including for dirty sibling worktrees."""
    inputs = INPUTS[name]
    target.mkdir()
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git", "-C", repo, "archive", pin, "--", *inputs], check=True, stdout=stream)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            if any(not (entry.isfile() or entry.isdir()) for entry in archive):
                raise ValueError(f"Unexpected link in {name}")
            archive.extractall(target, filter="data")
    if name in {"alpha-agent", "alpha-agent-sdk"}:
        selected = HOST_OVERLAY if development and name == "alpha-agent" else inputs
        return source_delta(repo, selected, target if development else None)
    return None


def pip(python, command, *args, cache=None):
    flags = ["--no-index", "--find-links", cache] if cache else []
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1", SOURCE_DATE_EPOCH="1704067200")
    if "--no-binary=pybullet" in args and sys.platform == "darwin":
        # PyBullet 3.2.7's bundled zlib defines fdopen before Apple's stdio declarations.
        env["CFLAGS"] = "-include stdio.h"
    subprocess.run([python, "-I", "-m", "pip", "--isolated", command, "-q", *flags, *args], check=True, env=env)


def dependencies(work, wheels, cache, development):
    venv.EnvBuilder(with_pip=True).create(work / "builder")
    python = work / "builder/bin/python"
    pip(python, "install", "--only-binary=:all:", "--require-hashes", "-r", RELEASE / "locks/build.txt", cache=cache)
    lock = RELEASE / "locks/host.txt"
    # An explicitly pinned, locally compiled wheel can accelerate macOS development.
    # Production always builds from the upstream hash lock.
    if development and cache:
        local = (RELEASE / "constraints/development-pybullet.sha256").read_text().splitlines()
        hashes = [checksum for checksum, name in map(str.split, local) if (cache / name).is_file()]
        if hashes:
            flags = " ".join("--hash=sha256:" + checksum for checksum in hashes)
            text = lock.read_text().replace("pybullet==3.2.7 ", f"pybullet==3.2.7 {flags} ")
            lock = work / "development.txt"
            lock.write_text(text)
    native_options = ["--only-binary=:all:"]
    if sys.platform == "darwin" and lock == RELEASE / "locks/host.txt":
        # Compile the locked upstream sdist even when the directory also holds
        # local development wheels. Never reuse pip's wheel cache for that build.
        native_options.extend(["--no-binary=pybullet", "--no-cache-dir"])
    pip(
        python,
        "wheel",
        "--wheel-dir",
        wheels,
        "--require-hashes",
        "--no-build-isolation",
        *native_options,
        "-r",
        lock,
        cache=cache,
    )
    return python


def package_digest(archive, module):
    files = {
        path: sha256(archive.read(path)).hexdigest()
        for path in archive.namelist()
        if path.startswith(module + "/") and not path.endswith("/")
    }
    if f"{module}/__init__.py" not in files:
        raise ValueError(f"Missing package {module}")
    return sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def wheel_info(wheel, spec):
    from email.parser import BytesParser

    with ZipFile(wheel) as archive:
        (metadata,) = [path for path in archive.namelist() if path.endswith(".dist-info/METADATA")]
        msg = BytesParser().parsebytes(archive.read(metadata))
        if msg["Version"] != spec["version"] or msg["Name"].replace("_", "-") != spec["name"]:
            raise ValueError(f"Unexpected component name or version in {wheel.name}")
        result = {
            "name": spec["name"],
            "version": spec["version"],
            "commit": spec["commit"],
            "wheel_sha256": digest(wheel),
            "files_sha256": package_digest(archive, spec["module"]),
        }
    return result


def build_component(name, spec, repo, work, output, python, development, built):
    tracked_checkout(repo, spec["commit"])
    target = work / name
    delta = stage(repo, name, target, spec["commit"], development)
    project = target / spec.get("project", "")
    metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    if metadata["version"] != spec["version"]:
        raise ValueError(f"{name} expected {spec['version']}, got {metadata['version']}")
    if name == "alpha-agent":
        write_json(
            project / "alpha_agent/rigo/configs/distribution.json", {"alpha-gym": built["alpha-gym"]["identity"]}
        )
    wheels = output / "wheelhouse"
    before = set(wheels.iterdir())
    pip(python, "wheel", "--no-index", "--no-deps", "--no-build-isolation", "--wheel-dir", wheels, project)
    (wheel,) = set(wheels.iterdir()) - before
    for license_name in ("LICENSE", "NOTICE", "LICENSE_GEMMA.txt"):
        if (target / license_name).is_file():
            shutil.copyfile(target / license_name, output / "licenses" / f"{name}-{license_name}")
    if name == "alpha-gym":
        shutil.copyfile(target / "alpha_gym/assets/provenance.yaml", output / "licenses/alpha-gym-assets.yaml")
    return {
        "identity": wheel_info(wheel, spec),
        "repository": spec["repository"],
        "module": spec["module"],
        "delta_sha256": delta,
        "wheel": wheel.name,
    }


def component_locks():
    locks = tomllib.loads((RELEASE / "components.toml").read_text())["components"]
    if set(locks) != set(INPUTS):
        raise ValueError("Release component set differs from the build inputs")
    if any((RELEASE / "patches").rglob("*.patch")):
        raise ValueError("Remove obsolete release patches before building")
    for name, spec in locks.items():
        if "patch_sha256" in spec:
            raise ValueError(f"{name} has an obsolete source patch pin")
        pattern = "checkout" if name in {"alpha-agent", "alpha-agent-sdk"} else "[0-9a-f]{40}"
        if not re.fullmatch(pattern, spec["commit"]):
            raise ValueError(f"Invalid commit pin for {name}")
    return locks


def components(args, work, output, python, locks):
    head = args.host_commit or (git(ROOT, "rev-parse", "HEAD").decode().strip() if args.development else None)
    if not head:
        raise ValueError("Production requires --host-commit with the full CI checkout SHA")
    tracked_checkout(ROOT, head)
    policy = args.checkouts / locks["hive-umi"]["checkout"]
    link = git(policy, "ls-tree", locks["hive-umi"]["commit"], "third_party/openpi").decode().split()
    if link[:3] != ["160000", "commit", locks["openpi-client"]["commit"]]:
        raise ValueError("OpenPI pin differs from the alpha_policy submodule")
    built = {}
    for name, spec in locks.items():
        repo = args.checkouts / spec["checkout"]
        if spec["commit"] == "checkout":
            repo, spec["commit"] = ROOT, head
        spec["name"] = name
        print(f"Building {name} {spec['version']} at {spec['commit']}", flush=True)
        built[name] = build_component(name, spec, repo, work, output, python, args.development, built)
    return built


def copy_public(source, dest, extensions=None):
    if not source.is_dir():
        raise ValueError(f"Required release input missing: {source.name}")
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if EXCLUDED.intersection(relative.parts) or not path.is_file():
            continue
        if path.is_symlink() or path.name.startswith(".") or path.name.endswith((".key", ".pem", ".local.json")):
            raise ValueError(f"Refusing non-public file {relative}")
        if extensions and path.suffix not in extensions:
            continue
        (dest / relative).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest / relative)


def copy_docs(args, output):
    copy_public(args.documentation, output / "documentation")
    copy_public(args.schemas, output / "schemas", {".json"})
    copy_public(ROOT / "examples", output / "examples", {".py", ".md", ".toml", ".json", ".yaml", ".yml"})
    for path in ("index.html", "en/index.html", "zh/index.html", "en/assets", "zh/assets"):
        if not (output / "documentation" / path).exists():
            raise ValueError(f"Required documentation missing: {path}")
    if not list((output / "schemas").rglob("*.json")) or not (output / "examples/quickstart/smoke.py").is_file():
        raise ValueError("Generate SDK schemas and include examples/quickstart/smoke.py")
    shutil.copyfile(RELEASE / "INSTALL.md", output / "README.md")
    shutil.copyfile(RELEASE / "LICENSES.md", output / "licenses/README.md")
    shutil.copyfile(ROOT / "scripts/verify_release.py", output / "verify_release.py")


def development_delta(development):
    # Account for the generator, release profile, examples and documentation in addition
    # to per-wheel source deltas. Avoid unrelated local folders and machine credentials.
    inputs = (
        *(HOST_OVERLAY if development else INPUTS["alpha-agent"]),
        "sdk",
        "examples",
        "docs/site",
        "mkdocs.yml",
        "release",
        "scripts/build_release.py",
        "scripts/verify_release.py",
        "scripts/build_docs.py",
        "scripts/generate_reference.py",
        "scripts/tool_reference.py",
        ".github/workflows/release.yml",
    )
    diff = git(ROOT, "diff", "--binary", "HEAD", "--", *inputs)
    untracked = git(ROOT, "ls-files", "--others", "--exclude-standard", "-z", "--", *inputs)
    if not diff and not untracked:
        return None
    if not development:
        raise ValueError("Release sources differ from the pinned checkout")
    result = sha256(diff)
    for entry in sorted(untracked.split(b"\0")):
        if entry:
            path = ROOT / os.fsdecode(entry)
            if path.is_symlink() or path.name.endswith((".key", ".pem", ".env", ".local.json")):
                raise ValueError("Unexpected private development source")
            result.update(entry + b"\0" + digest(path).encode())
    return result.hexdigest()


def assemble(args, work, output):
    for directory in ("wheelhouse", "licenses"):
        (output / directory).mkdir(parents=True)
    tag = f"{platform.system().lower()}-{platform.machine()}-cp{sys.version_info.major}{sys.version_info.minor}"
    if not re.fullmatch(r"(darwin-arm64|linux-x86_64)-cp31[12]", tag) or sys.implementation.name != "cpython":
        raise ValueError(f"Unsupported release target: {tag}")
    locks = component_locks()
    delta = development_delta(args.development)
    python = dependencies(work, output / "wheelhouse", args.wheel_cache, args.development)
    built = components(args, work, output, python, locks)
    copy_docs(args, output)
    for part in ("components.toml", "profiles", "constraints", "locks"):
        source = RELEASE / part
        if source.is_dir():
            copy_public(source, output / "release" / part)
        else:
            (output / "release").mkdir(exist_ok=True)
            shutil.copyfile(source, output / "release" / part)
    write_json(
        output / "compatibility.json",
        {
            "target": tag,
            "platform": platform.system(),
            "machine": platform.machine(),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "profile": "host",
            "components": {name: item["identity"]["version"] for name, item in built.items()},
        },
    )
    if development_delta(args.development) != delta:
        raise ValueError("Release sources changed during the build. Retry with stable inputs")
    files = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(
        output / "MANIFEST.json",
        {
            "schema": "rigo.release/v1",
            "target": tag,
            "development": args.development,
            "components": built,
            "git_delta_sha256": delta,
            "files": files,
        },
    )
    files["MANIFEST.json"] = digest(output / "MANIFEST.json")
    (output / "SHA256SUMS").write_text("".join(f"{value}  {key}\n" for key, value in sorted(files.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkouts", type=Path, default=ROOT.parent, help="Directory holding pinned sibling repositories"
    )
    parser.add_argument("--host-commit", help="Full Git SHA of the host checkout")
    parser.add_argument("--development", action="store_true", help="Include recorded host and SDK edits")
    parser.add_argument(
        "--wheel-cache", type=Path, help="Offline, hash-checked wheels and macOS PyBullet source archive"
    )
    parser.add_argument("--documentation", type=Path, default=ROOT / "build/docs")
    parser.add_argument("--schemas", type=Path, default=ROOT / "build/docs-reference/data/schemas")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rigo-build-", dir=output.parent) as temp:
        stage_dir = Path(temp)
        assemble(args, stage_dir, stage_dir / "release")
        (stage_dir / "release").rename(output)
    print(f"{output}\nSHA256SUMS {digest(output / 'SHA256SUMS')}")


if __name__ == "__main__":
    main()
