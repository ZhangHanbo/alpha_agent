import json
from pathlib import Path

import numpy as np
import pytest


_SNAPSHOTS = Path(__file__).with_name("snapshots")
_VOLATILE_FIELDS = {
    "initialization_s",
    "episode_id",
    "created",
    "duration_s",
    "elapsed_s",
    "ended",
    "expires_monotonic",
    "latency_s",
    "sim_step",
    "sim_time_s",
    "started",
    "t_mono",
    "t_wall",
    "wall_s",
}


def normalize(value, *, path_root=None):
    if isinstance(value, dict):
        return {key: normalize(item, path_root=path_root) for key, item in value.items() if key not in _VOLATILE_FIELDS}
    if isinstance(value, list | tuple):
        return [normalize(item, path_root=path_root) for item in value]
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str) and path_root is not None and path_root in value:
        return value.replace(path_root, "$FIXTURE")
    return value


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


@pytest.fixture
def golden(request):
    def compare(name, actual):
        path = _SNAPSHOTS / f"{name}.json"
        serialized = canonical_json(actual)
        if request.config.getoption("--update-golden", default=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(serialized, encoding="utf-8")
        else:
            assert path.read_text(encoding="utf-8") == serialized

    return compare
