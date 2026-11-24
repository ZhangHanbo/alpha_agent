"""Validate transfer runtime source and capture the code actually loaded."""

from __future__ import annotations

from pathlib import Path
import subprocess


def source_identity(root, revision, source_path, name):
    root = Path(root).expanduser().resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE).strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel")).resolve()
        commit = git("rev-parse", "HEAD")
        checked = (source_path,) if isinstance(source_path, str) else tuple(source_path)
        edits = git("status", "--porcelain", "--untracked-files=no", "--", *checked)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{name} needs a Git checkout at {revision}") from error
    if top != root or commit != revision or edits:
        raise ValueError(f"{name} needs clean tracked source at {revision} in {root}")
    return {"source_root": str(root), "commit": commit}


def loaded_checkout(module, revision, relative, configured=None):
    location = Path(module.__file__).resolve()
    relative = Path(relative)
    root = location.parents[len(relative.parts)]
    if location != root / relative / "__init__.py":
        raise ValueError(f"Unexpected source path for {module.__name__}: {location}")
    if configured and root != Path(configured).expanduser().resolve():
        raise ValueError(f"{module.__name__} was imported from {root}, outside the configured checkout")
    return source_identity(root, revision, str(relative), module.__name__)
