"""Typed mapping snapshots of the host's public data, including extension fields."""

from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import PurePath
from types import UnionType
from typing import Any, Self, Union, get_args, get_origin, get_type_hints


@cache
def _fields(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _wrap(value: Any, annotation: Any = None) -> Any:
    if value is None or isinstance(value, Record):
        return value
    if get_origin(annotation) in (Union, UnionType):
        annotation = next((a for a in get_args(annotation) if a is not type(None)), None)
    if isinstance(value, Mapping):
        if isinstance(annotation, type) and issubclass(annotation, Record):
            return annotation.from_dict(value)
        if get_origin(annotation) in (dict, Mapping) and get_args(annotation):
            item_type = get_args(annotation)[1]
            return Record({k: _wrap(v, item_type) for k, v in value.items()})
        return Record(value)
    if isinstance(value, list | tuple):
        args = get_args(annotation)
        return [_wrap(v, args[0] if args else None) for v in value]
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if type(value).__module__ == "numpy" and hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, PurePath):
        return str(value)
    return value


class Record(Mapping[str, Any]):
    """Attribute access and mapping access share the same snapshot.

    Unknown extension fields round-trip. Use square brackets for field names
    that collide with Mapping methods. Missing fields never imply success.
    """

    def __init__(self, raw: Mapping[str, Any] | None = None, /, **fields: Any):
        annotations = _fields(type(self))
        data = dict(raw or {})
        data.update(fields)
        self._data = {key: _wrap(value, annotations.get(key)) for key, value in data.items()}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        if not isinstance(raw, Mapping):
            raise TypeError(f"{cls.__name__} requires a mapping")
        return cls(raw)

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, key: str) -> Any:
        try:
            return object.__getattribute__(self, "_data")[key]
        except KeyError:
            raise AttributeError(key) from None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"
