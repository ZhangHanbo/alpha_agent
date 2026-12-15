"""Identify the AlphaGym wheel paired with an installed Rigo host, independent of Git."""

from __future__ import annotations

from importlib import metadata, util
import json
from pathlib import Path
import re
import sys
from typing import Any, cast

from .digest import file_sha256, fingerprint, is_sha256


_PIN = Path(__file__).resolve().parents[1] / "configs" / "distribution.json"


def _verified_files(distribution: metadata.Distribution, module: str) -> str:
    """Hash the actual package payload and reject shadowing or extra modules."""
    spec = util.find_spec(module)
    package = Path(str(distribution.locate_file(module)))
    if (
        spec is None
        or not spec.origin
        or not package.is_dir()
        or package.is_symlink()
        or Path(spec.origin).resolve() != package.resolve() / "__init__.py"
    ):
        raise ValueError(f"{module} imports do not match its installed distribution")
    recorded = {
        str(item) for item in distribution.files or () if item.parts[0] == module and "__pycache__" not in item.parts
    }
    payload = {}
    for path in package.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            raise ValueError(f"{module} wheel contains a symbolic link")
        if path.is_file():
            payload[path.relative_to(package.parent).as_posix()] = file_sha256(path)
    if not recorded or recorded != payload.keys():
        raise ValueError(f"{module} installed files differ from the wheel record")
    return fingerprint(payload)


def installed_alphagym_identity() -> dict[str, str]:
    """Use the host's build-time pin, never infer an approved digest from the worker."""
    try:
        raw = json.loads(_PIN.read_text(encoding="utf-8"))["alpha-gym"]
        distribution = metadata.distribution("alpha-gym")
    except (FileNotFoundError, KeyError, metadata.PackageNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError("Install the paired Rigo release wheels or configure an AlphaGym checkout") from exc
    if not isinstance(raw, dict):
        raise ValueError("Malformed AlphaGym wheel identity")
    pin = cast(dict[str, str], raw)
    if (
        pin.get("name") != "alpha-gym"
        or pin.get("version") != distribution.version
        or not re.fullmatch("[0-9a-f]{40}", str(pin.get("commit", "")))
        or not is_sha256(pin.get("wheel_sha256"))
        or pin.get("files_sha256") != _verified_files(distribution, "alpha_gym")
    ):
        raise ValueError("AlphaGym version or installed payload differs from the Rigo release")
    return pin


def verify_installed_alphagym(config: dict[str, Any]) -> dict[str, str]:
    if any(config.get(key) for key in ("source_root", "source_commit", "allow_dirty")):
        raise ValueError("AlphaGym distribution and checkout settings cannot be combined")
    if config.get("runtime_python"):
        # Normalize the directory, never the executable symlink shared by distinct virtual environments.
        worker = Path(config["runtime_python"])
        host = Path(sys.executable)
        if worker.name != host.name or worker.parent.resolve() != host.parent.resolve():
            raise ValueError("The AlphaGym distribution mode requires the paired host interpreter")
    if any(key in config.get("env", {}) for key in ("PYTHONPATH", "PYTHONHOME")):
        raise ValueError("Installed AlphaGym cannot override Python import paths")
    actual = installed_alphagym_identity()
    if config.get("source_distribution") != actual:
        raise ValueError("The AlphaGym worker identity differs from the requested release")
    return actual


def alphagym_runtime() -> dict[str, Any]:
    """Return portable AlphaGym identity and the installed interpreter for an env_id worker."""
    return {"runtime_python": sys.executable, "source_distribution": installed_alphagym_identity()}
