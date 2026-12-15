"""Deterministic and atomic JSON artifact I/O."""

from collections.abc import Hashable, Mapping, Sequence
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, cast

import numpy as np


def compact_json(value: Any) -> str:
    """Serialize model and training data deterministically, including NumPy arrays."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=lambda x: x.tolist())


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_config(path: Path) -> Any:
    """Load a mapping without letting duplicate keys silently change permissions."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"Expected unique string configuration keys, got {key!r}")
            result[key] = item
        return result

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return json.loads(text, object_pairs_hook=unique)
    import yaml

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node: Any, deep: bool = False) -> dict[Hashable, Any]:
            values = super().construct_mapping(node, deep=deep)
            if len(values) != len(node.value) or not all(isinstance(k, str) for k in values):
                raise ValueError("Expected unique string configuration keys")
            return values

    try:
        return yaml.load(text, Loader=Loader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid experiment YAML") from exc


def write_new_json(path: str | os.PathLike[str], value: Any) -> None:
    """Publish a new JSON artifact atomically, preserving an existing artifact."""
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in cast(Mapping[object, Any], value).items()}
    if isinstance(value, tuple | list):
        return [json_value(item) for item in cast(Sequence[Any], value)]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return cast(object, value.item())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: str | os.PathLike[str], value: Any) -> None:
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(json_value(value), stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json_artifact(path: Path, value: Any, *, exclusive: bool = False) -> None:
    with TemporaryDirectory(prefix=".record-", dir=path.parent) as work:
        pending = Path(work) / path.name
        pending.write_text(compact_json(value) + "\n")
        if exclusive:
            path.hardlink_to(pending)
        else:
            pending.replace(path)
