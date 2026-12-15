"""Inspect and validate source provenance for pinned runtimes."""

from collections.abc import Iterable
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from types import ModuleType
from typing import TypedDict

from .digest import file_sha256


class CheckoutState(TypedDict):
    path: str
    commit: str | None
    dirty: bool | None
    dirty_diff_sha256: str | None


class SourceIdentity(TypedDict):
    source_root: str
    commit: str


def git_state(source: str | os.PathLike[str]) -> CheckoutState:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(source), *args], stderr=subprocess.DEVNULL, timeout=10)

    try:
        revision = git("rev-parse", "HEAD").decode().strip()
        status = git("status", "--porcelain", "-z", "--untracked-files=all")
        digest = sha256(git("diff", "--binary", "HEAD") if status else b"")
        if status:
            digest.update(status)
            for name in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
                if name:
                    path = Path(source) / os.fsdecode(name)
                    digest.update(name)
                    if path.is_symlink():
                        digest.update(os.fsencode(os.readlink(path)))
                    elif path.is_file():
                        digest.update(file_sha256(path).encode())
        return {
            "path": str(source),
            "commit": revision,
            "dirty": bool(status),
            "dirty_diff_sha256": digest.hexdigest() if status else None,
        }
    except (OSError, subprocess.SubprocessError):
        return {"path": str(source), "commit": None, "dirty": None, "dirty_diff_sha256": None}


def git_text(source: str | os.PathLike[str], *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(source), *args], text=True, stderr=subprocess.PIPE).strip()


def source_identity(
    root: str | os.PathLike[str], revision: str, source_path: str | Iterable[str], name: str
) -> SourceIdentity:
    root = Path(root).expanduser().resolve()
    try:
        top = Path(git_text(root, "rev-parse", "--show-toplevel")).resolve()
        commit = git_text(root, "rev-parse", "HEAD")
        checked = (source_path,) if isinstance(source_path, str) else tuple(source_path)
        edits = git_text(root, "status", "--porcelain", "--untracked-files=no", "--", *checked)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{name} needs a Git checkout at {revision}") from error
    if top != root or commit != revision or edits:
        raise ValueError(f"{name} needs clean tracked source at {revision} in {root}")
    return {"source_root": str(root), "commit": commit}


def loaded_checkout(
    module: ModuleType, revision: str, relative: str | Path, configured: str | os.PathLike[str] | None = None
) -> SourceIdentity:
    if module.__file__ is None:
        raise ValueError(f"{module.__name__} has no source path")
    location = Path(module.__file__).resolve()
    relative = Path(relative)
    root = location.parents[len(relative.parts)]
    if location != root / relative / "__init__.py":
        raise ValueError(f"Unexpected source path for {module.__name__}: {location}")
    if configured and root != Path(configured).expanduser().resolve():
        raise ValueError(f"{module.__name__} was imported from {root}, outside the configured checkout")
    return source_identity(root, revision, str(relative), module.__name__)
