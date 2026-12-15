"""Lossless episode traces with binary arrays outside JSON metadata."""

from __future__ import annotations

import gzip
import json

import numpy as np


def write_trace(directory, history):
    arrays = {}
    cached = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            if id(value) not in cached:
                name = f"a{len(arrays)}"
                arrays[name] = value
                cached[id(value)] = name
            return {"ndarray": cached[id(value)]}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    encoded = encode(history)
    with gzip.open(directory / "trace.json.gz", "xt", encoding="utf-8") as stream:
        json.dump(encoded, stream, allow_nan=False)
    if arrays:
        np.savez_compressed(directory / "arrays.npz", **arrays)
