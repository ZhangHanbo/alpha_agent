"""Capture simulation-clock video and state in the backend process."""

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from .bundle import RECORDING_LEVELS, json_value, wall_time as _wall_time, write_json


def _frame(value):
    if isinstance(value, Mapping):
        value = value["rgb"]
    rgb = np.asarray(value)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Recordable camera frames must be RGB uint8")
    return np.ascontiguousarray(rgb)


def _state_values(mapping, prefix=""):
    for key, value in mapping.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            yield from _state_values(value, name)
        elif value is not None:
            array = np.asarray(value)
            if array.dtype.kind in "biuf" and np.all(np.isfinite(array)):
                yield name, array


def _state_file(path, rows):
    fields = {
        "sim_step": np.asarray([row["sim_step"] for row in rows], dtype=np.int64),
        "sim_time_s": np.asarray([row["sim_time_s"] for row in rows], dtype=np.float64),
        "t_wall": np.asarray([row["t_wall"] for row in rows], dtype=str),
        "request_id": np.asarray([row.get("request_id") or "" for row in rows], dtype=str),
        "interventions": np.asarray([json.dumps(row.get("interventions", ())) for row in rows], dtype=str),
    }
    samples = [dict(_state_values(row["state"])) for row in rows]
    for name in sorted({key for sample in samples for key in sample}):
        values = [sample.get(name) for sample in samples]
        template = next(value for value in values if value is not None)
        fields[f"state/{name}"] = np.stack([
            np.full(template.shape, np.nan) if value is None or value.shape != template.shape else value
            for value in values
        ])
    np.savez_compressed(path, **fields)


class WorkerRecorder:
    """Finite episode recorder. Camera rendering is performed only at sample ticks."""

    def __init__(self, config):
        self.directory = Path(config["directory"])
        self.level = config["level"]
        self.fps = config["fps"]
        if self.level not in RECORDING_LEVELS:
            raise ValueError(f"Unsupported recording level {self.level!r}")
        self._video = self.level in {"video", "full"}
        self._encoder = None
        self._index = {}
        self._next_sample = 0.0
        self._previous_step = None
        self._writers = {}
        self._state_streams = {}
        self._closed = False
        if self._video:
            try:
                from imageio_ffmpeg import write_frames
            except ImportError as error:
                raise RuntimeError("Video recording requires imageio-ffmpeg in the simulator worker") from error
            self._encoder = write_frames
            (self.directory / "video").mkdir()
            (self.directory / "state").mkdir()
            self._frame_stream = (self.directory / "video" / "frames.jsonl").open("x", encoding="utf-8")

    def _writer(self, name, rgb):
        if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
            raise ValueError(f"Unsafe camera name {name!r}")
        height, width = rgb.shape[:2]
        size, writer = self._writers.get(name, (None, None))
        if writer is None:
            size = (width, height)
            writer = self._encoder(
                self.directory / "video" / f"{name}.mp4", size, fps=self.fps,
                codec="libx264", macro_block_size=1, ffmpeg_log_level="error",
                output_params=[
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-g", "1",
                    "-preset", "ultrafast", "-tune", "zerolatency", "-threads", "1",
                    "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-flush_packets", "1",
                ],
            )
            writer.send(None)
            self._writers[name] = (size, writer)
        elif size != (width, height):
            raise ValueError(f"Camera {name!r} changed dimensions during the episode")
        return writer

    def _state_row(self, name, state, stamp, interventions=()):
        if name not in self._state_streams:
            path = self.directory / "state" / f"{name}.jsonl"
            self._state_streams[name] = path.open("x", encoding="utf-8")
        stream = self._state_streams[name]
        row = {**stamp, "state": json_value(state)}
        if interventions:
            row["interventions"] = json_value(interventions)
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        stream.flush()

    def capture(self, *, sim_step, sim_time_s, cameras, robot, objects=None, request_id=None,
                wall_time=None, interventions=()):
        """Capture one tick. Return sampled RGB frames for optional live streaming."""
        if self._closed or not self._video:
            return {}
        if self._previous_step is not None:
            if sim_step < self._previous_step:
                raise ValueError("Simulation step moved backwards during recording")
            if sim_step == self._previous_step:
                return {}
        self._previous_step = sim_step
        stamp = {"sim_step": int(sim_step), "sim_time_s": float(sim_time_s), "t_wall": wall_time or _wall_time(),
                 "request_id": request_id}
        video_due = sim_time_s >= self._next_sample - 1e-9
        if video_due or self.level == "full":
            self._state_row("robot", robot, stamp, interventions)
            if objects is not None:
                self._state_row("objects", objects, stamp)
        if not video_due:
            return {}
        self._next_sample = (int((sim_time_s + 1e-9) * self.fps) + 1) / self.fps
        sampled = cameras() if callable(cameras) else cameras
        frames = {}
        for name, value in sampled.items():
            rgb = _frame(value)
            self._writer(name, rgb).send(rgb)
            frames[name] = rgb
            entries = self._index.setdefault(name, [])
            index = {"frame": len(entries), **stamp}
            entries.append(index)
            self._frame_stream.write(json.dumps({"camera": name, **index}, allow_nan=False) + "\n")
        self._frame_stream.flush()
        return frames

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self._video:
            return
        failures = []
        for _, writer in self._writers.values():
            try:
                writer.close()
            except (OSError, RuntimeError) as error:
                failures.append(error)
        self._frame_stream.close()
        for name, stream in self._state_streams.items():
            stream.close()
            rows_path = self.directory / "state" / f"{name}.jsonl"
            with rows_path.open(encoding="utf-8") as rows:
                _state_file(rows_path.with_suffix(".npz"), [json.loads(row) for row in rows])
            rows_path.unlink()
        if failures:
            raise RuntimeError("Rigo video encoder failed") from failures[0]
        write_json(self.directory / "video" / "index.json", {"fps": self.fps, "cameras": self._index})
        (self.directory / "video" / "frames.jsonl").unlink()
