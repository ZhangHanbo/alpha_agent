"""Offline release invariants. No checkout construction, native simulator or external network."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from alpha_agent.rigo.app.readiness import check_worker
from alpha_agent.rigo.core import installed
from scripts import build_release, verify_release


@pytest.fixture
def distribution(tmp_path, monkeypatch):
    package = tmp_path / "alpha_gym"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text('"""Test wheel."""')
    wheel = tmp_path / "wheel.zip"
    with ZipFile(wheel, "w") as archive:
        archive.write(init, "alpha_gym/__init__.py")
    with ZipFile(wheel) as archive:
        payload = build_release.package_digest(archive, "alpha_gym")
    pin = dict(name="alpha-gym", commit="f" * 40, version="0.6.0", wheel_sha256="e" * 64, files_sha256=payload)
    record = tmp_path / "distribution.json"
    record.write_text(json.dumps({"alpha-gym": pin}))
    spec = SimpleNamespace(origin=init)
    dist = SimpleNamespace(version=pin["version"], locate_file=tmp_path.joinpath, files=[Path("alpha_gym/__init__.py")])
    monkeypatch.setattr(installed, "_PIN", record)
    monkeypatch.setattr(installed, "util", SimpleNamespace(find_spec=lambda _: spec))
    monkeypatch.setattr(installed.metadata, "distribution", lambda _: dist)
    return pin, init, spec, dist


def test_wheel_identity_can_be_used_without_a_checkout(distribution):
    pin, *unused = distribution
    runtime = installed.alphagym_runtime()
    assert runtime == {"runtime_python": sys.executable, "source_distribution": pin}
    check_worker({"backend": "alphagym", "simulator": {**runtime, "env_id": "playground.franka"}})
    with pytest.raises(ValueError, match="differs"):
        installed.verify_installed_alphagym({"source_distribution": {**pin, "commit": "a" * 40}})


@pytest.mark.parametrize("change", ["files", "added", "missing", "shadow", "version", "missing-record"])
def test_changed_or_shadowed_wheel_rejected(distribution, change):
    pin, init, spec, dist = distribution
    if change == "files":
        init.write_text("changed")
    elif change == "added":
        init.with_name("shadow.py").write_text("changed")
    elif change == "missing":
        init.unlink()
    elif change == "shadow":
        spec.origin = init.parent.parent / "__init__.py"
    elif change == "version":
        dist.version = "0.7"
    else:
        dist.files = None
    with pytest.raises(ValueError):
        installed.verify_installed_alphagym({"source_distribution": pin})


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_root": "."},
        {"source_commit": "a" * 40},
        {"allow_dirty": True},
        {"runtime_python": "external"},
        {"env": {"PYTHONPATH": "external"}},
    ],
)
def test_installed_and_checkout_modes_are_distinct(distribution, overrides):
    with pytest.raises(ValueError):
        installed.verify_installed_alphagym({**installed.alphagym_runtime(), **overrides})


def test_release_verifier_checks_the_exact_inventory(tmp_path):
    (tmp_path / "README.md").write_text("offline")
    expected = {"schema": "rigo.release/v1", "files": {"README.md": sha256(b"offline").hexdigest()}}
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(json.dumps(expected))
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(
        "".join(f"{verify_release.digest(path)}  {path.name}\n" for path in sorted((manifest, tmp_path / "README.md")))
    )
    trusted = verify_release.digest(sums)
    assert verify_release.verify_files(tmp_path, trusted) == expected
    with pytest.raises(ValueError, match="trusted"):
        verify_release.verify_files(tmp_path, "f" * 64)
    extra = tmp_path / "extra"
    extra.write_text("unlisted")
    with pytest.raises(ValueError, match="inventory"):
        verify_release.verify_files(tmp_path, trusted)
    extra.unlink()
    (tmp_path / "README.md").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_release.verify_files(tmp_path, trusted)


def test_production_rejects_dirty_sources_and_dev_records_the_content(tmp_path, monkeypatch):
    source = tmp_path / "repo"
    source.mkdir()
    file = source / "file.py"
    file.write_text("v1")
    monkeypatch.setattr(build_release, "git", lambda *args: b"file.py\x00")
    with pytest.raises(ValueError, match="Dirty"):
        build_release.source_delta(source, ("file.py",), None)
    target = tmp_path / "target"
    first = build_release.source_delta(source, ("file.py",), target)
    file.write_text("v2")
    assert build_release.source_delta(source, ("file.py",), target) != first
    assert (target / "file.py").read_text() == "v2"


def test_pinned_components_are_exact_and_match_the_sdk_host_dependencies():
    root = build_release.ROOT
    specs = build_release.component_locks()
    sdk = tomllib.loads((root / "sdk/pyproject.toml").read_text())["project"]
    assert specs["alpha-agent-sdk"]["version"] == sdk["version"]
    assert {name for name, spec in specs.items() if spec["commit"] == "checkout"} == {"alpha-agent", "alpha-agent-sdk"}
    for name, spec in specs.items():
        if spec["commit"] != "checkout":
            assert len(bytes.fromhex(spec["commit"])) == 20
        if name != "alpha-agent-sdk":
            assert any(
                value.startswith(name) and value.endswith("==" + spec["version"])
                for value in sdk["optional-dependencies"]["host"]
            )


@pytest.mark.parametrize("change", ["abbreviated", "checkout", "patch-pin", "patch-file"])
def test_sibling_sources_require_exact_unpatched_revisions(tmp_path, monkeypatch, change):
    monkeypatch.setattr(build_release, "RELEASE", tmp_path)
    commits = {
        name: "checkout" if name in {"alpha-agent", "alpha-agent-sdk"} else "a" * 40 for name in build_release.INPUTS
    }
    if change in {"abbreviated", "checkout"}:
        commits["hive-umi"] = "abcdef0" if change == "abbreviated" else "checkout"
    lock = "".join(f'[components.{name}]\ncommit = "{commit}"\n' for name, commit in commits.items())
    if change == "patch-pin":
        lock += 'patch_sha256 = "' + "f" * 64 + '"'
    elif change == "patch-file":
        (tmp_path / "patches").mkdir()
        (tmp_path / "patches/cap-harness.patch").write_text("obsolete")
    (tmp_path / "components.toml").write_text(lock)
    with pytest.raises(ValueError, match="patch|commit pin"):
        build_release.component_locks()


def test_checkout_must_equal_full_pin(tmp_path, monkeypatch):
    head = "a" * 40
    monkeypatch.setattr(build_release, "git", lambda *args: head.encode())
    assert build_release.tracked_checkout(tmp_path, head) == head
    with pytest.raises(ValueError, match="checkout differs"):
        build_release.tracked_checkout(tmp_path, "b" * 40)


def test_offline_macos_production_uses_only_locked_pybullet_source(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(build_release.sys, "platform", "darwin")
    monkeypatch.setattr(build_release.venv.EnvBuilder, "create", lambda *args: None)
    monkeypatch.setattr(build_release, "pip", lambda *args, cache: calls.append((args, cache)))
    cache = tmp_path / "cache"
    cache.mkdir()
    # Even a development wheel in the offline directory must not change the production lock.
    wheel = (build_release.RELEASE / "constraints/development-pybullet.sha256").read_text().split()[1]
    (cache / wheel).touch()
    build_release.dependencies(tmp_path, tmp_path / "wheels", cache, development=False)
    (install, build_cache), (runtime, runtime_cache) = calls
    assert build_cache == runtime_cache == cache
    for args in (install, runtime):
        assert "--only-binary=:all:" in args
        assert "--require-hashes" in args
    assert runtime[-1] == build_release.RELEASE / "locks/host.txt"
    assert {"--no-cache-dir", "--no-binary=pybullet", "--no-build-isolation"} <= set(runtime)
