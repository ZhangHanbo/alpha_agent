"""Versioned, append-only episode evidence shared by the Rigo entry points."""

from collections.abc import Mapping
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic
from typing import Any

import numpy as np

from ..core.clock import wall_time as wall_time
from ..core.digest import file_sha256 as hash_file
from ..core.jsonio import json_value as json_value, write_json as write_json
from ..core.provenance import git_state
from ..contracts.events import Event, EventChannel, EventKind
from .trace import write_trace


BUNDLE_VERSION = "rigo.bundle/v1"
EVENT_VERSION = "rigo.event/v1"
RECORDING_LEVELS = ("off", "turns", "video", "full")
CHANNELS = frozenset({"public", "operator", "evaluator"})
_PRIVATE_FIELDS = frozenset(
    {
        "evaluator_annex",
        "fault_schedule",
        "faults",
        "ground_truth",
        "identified_cause",
        "injected_faults",
        "private_state",
        "privileged",
        "privileged_state",
        "symbolic_goals",
        "true_predicates",
    }
)


def public_value(value):
    if isinstance(value, Mapping):
        return {str(key): public_value(item) for key, item in value.items() if key not in _PRIVATE_FIELDS}
    if isinstance(value, list | tuple):
        return [public_value(item) for item in value]
    return json_value(value)


def has_private_fields(value):
    if isinstance(value, dict):
        return bool(_PRIVATE_FIELDS.intersection(value)) or any(has_private_fields(item) for item in value.values())
    if isinstance(value, list):
        return any(has_private_fields(item) for item in value)
    return False


def _files(directory):
    return {
        item.relative_to(directory).as_posix(): {"sha256": hash_file(item), "bytes": item.stat().st_size}
        for item in sorted(directory.rglob("*"))
        if item.is_file() and not item.is_symlink() and item != directory / "manifest.json"
    }


def start_run(directory, config, *, argv=(), dependencies=None, client=None):
    """Write the run identity before starting a worker or agent."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sources = {"alpha_agent": Path(__file__).resolve().parents[3], **(dependencies or {})}
    path = directory / "run.json"
    value = {
        "version": "rigo.run/v1",
        "argv": list(argv),
        "config": config,
        "git": {name: git_state(source) for name, source in sources.items() if source},
        "host": {"platform": platform.platform(), "machine": platform.machine(), "name": platform.node()},
        "python": {
            "host": sys.executable,
            "version": platform.python_version(),
            "worker": config.get("simulator", {}).get("runtime_python"),
        },
        "client": client,
        "started": wall_time(),
        "ended": None,
    }
    write_json(path, value)
    return value


def finish_run(directory, value, *, client=None):
    value = {**value, "ended": wall_time()}
    if client is not None:
        value["client"] = client
    write_json(Path(directory) / "run.json", value)
    return value


class EpisodeBundle:
    """Persist one episode. Only the host writes events and finals."""

    def __init__(self, directory, case, *, driver, mode, recording="video", provenance=None, fps=10):
        if recording not in RECORDING_LEVELS:
            raise ValueError(f"Unsupported recording level {recording!r}")
        if type(fps) not in (int, float) or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Recording FPS must be finite and positive")
        self.directory = Path(directory).absolute()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._lock = RLock()
        self._sequence = 0
        self._sim_step = self._sim_time_s = None
        self._finalized = False
        self._result_persisted = False
        self._manifest = {
            "version": BUNDLE_VERSION,
            "episode": self.directory.name,
            "case": json_value(case),
            "driver": driver,
            "mode": mode,
            "recording": recording,
            "provenance": json_value(provenance or {}),
            "started": wall_time(),
            "ended": None,
            "files": {},
            "complete": False,
        }
        if (self.directory / "manifest.json").exists():
            raise FileExistsError(f"Episode bundle already exists: {self.directory}")
        write_json(self.directory / "manifest.json", self._manifest)
        self._events = (self.directory / "events.jsonl").open("x", encoding="utf-8")

    def record_worker_config(self):
        return {"directory": str(self.directory), "level": self._manifest["recording"], "fps": self.fps}

    def update_provenance(self, values):
        with self._lock:
            if self._finalized:
                return
            self._manifest["provenance"].update(json_value(values))
            if "mode" in values:
                self._manifest["mode"] = values["mode"]
            write_json(self.directory / "manifest.json", self._manifest)

    def emit(
        self,
        kind: EventKind | str,
        payload: dict[str, Any] | None = None,
        *,
        channel: EventChannel = "public",
        request_id: str | None = None,
        sim_step: int | None = None,
        sim_time_s: float | None = None,
    ) -> Event | None:
        if channel not in CHANNELS or not isinstance(kind, str) or not kind:
            raise ValueError("Invalid Rigo event kind or channel")
        if kind.startswith("fault.") and channel != "evaluator":
            raise ValueError("Fault events require the evaluator channel")
        if kind.startswith("operator.") and channel != "operator":
            raise ValueError("Operator events require the operator channel")
        with self._lock:
            if self._finalized:
                return None
            if sim_step is not None:
                self._sim_step = max(self._sim_step or 0, sim_step)
            if sim_time_s is not None:
                self._sim_time_s = max(self._sim_time_s or 0.0, sim_time_s)
            event: Event = {
                "version": EVENT_VERSION,
                "seq": self._sequence,
                "t_wall": wall_time(),
                "t_mono": monotonic(),
                "sim_step": self._sim_step if sim_step is None else sim_step,
                "sim_time_s": self._sim_time_s if sim_time_s is None else sim_time_s,
                "episode": self.directory.name,
                "request_id": request_id,
                "channel": channel,
                "kind": kind,
                "payload": public_value(payload or {}) if channel == "public" else json_value(payload or {}),
            }
            self._events.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            self._events.flush()
            self._sequence += 1
            return event

    def append_agent_record(self, name, payload):
        """Append an unfiltered agent exchange to the episode's raw input and output."""
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".jsonl") or "\\" in name:
            raise ValueError("Agent record name must be a JSONL filename")
        with self._lock:
            if self._finalized:
                return
            directory = self.directory / "agent"
            directory.mkdir(exist_ok=True)
            with (directory / name).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(json_value(payload), separators=(",", ":"), allow_nan=False) + "\n")

    def persist_result(self, result):
        """Save the durable native result before acknowledging MCP finish."""
        with self._lock:
            if self._result_persisted:
                return
            fields = dict(result)
            history = fields.pop("history", ())
            annex = fields.pop("evaluator_annex", {})
            if self._manifest["recording"] == "off":
                history = [_without_images(turn) for turn in history]
            with TemporaryDirectory(dir=self.directory) as temporary:
                temporary = Path(temporary)
                write_trace(temporary, history)
                for path in temporary.iterdir():
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                    os.replace(path, self.directory / path.name)
            write_json(self.directory / "evaluator-annex.json", annex)
            write_json(self.directory / "result.json", fields)
            self._result_persisted = True

    def finalize(self, result=None, *, complete=True):
        """Close the event log and atomically index the files that survived."""
        with self._lock:
            if self._finalized:
                return dict(self._manifest)
            if result is not None:
                self.persist_result(result)
            self._events.flush()
            os.fsync(self._events.fileno())
            indexed = _files(self.directory)
            self._manifest.update(complete=bool(complete and self._result_persisted), ended=wall_time(), files=indexed)
            write_json(self.directory / "manifest.json", self._manifest)
            self._events.close()
            self._finalized = True
            return dict(self._manifest)


def _without_images(value):
    if isinstance(value, dict):
        return {key: _without_images(item) for key, item in value.items() if key not in {"rgb", "depth", "mask"}}
    if isinstance(value, tuple | list):
        return [_without_images(item) for item in value]
    return value
