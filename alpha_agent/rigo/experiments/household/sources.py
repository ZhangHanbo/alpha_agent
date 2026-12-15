"""On-demand source inventory and LeRobot proposal inspection."""

from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import sqlite3

from ...core.digest import file_sha256, fingerprint


@dataclass(frozen=True)
class Source:
    name: str
    version: str
    role: str

    @property
    def spec(self):
        return f"{self.name}:{self.version}"


SOURCES = (
    Source("robocasa365", "pretrain-composite", "train_proposals"),
    Source("robocasa365", "pretrain-atomic", "train_proposals"),
    Source("behavior-1k-2026-challenge-demos", "v3again", "holdout"),
    Source("libero", "version1", "importer_smoke"),
    Source("vifailback-dataset", "lerobot", "deferred"),
    Source("robotwin-lawam-eef", "v1", "deferred"),
    Source("robodojo", "v1", "deferred"),
    Source("openx-embodiment", "lerobot", "deferred"),
    Source("abc-130k", "v2", "deferred"),
    Source("molmoact2-bimanual-yam", "v1", "deferred"),
)

_ROWS = """
SELECT c.name, c.access, c.state, c.license, c.license_url, c.project,
       v.version, v.state AS version_state, v.size, v.files, v.formats_json,
       v.source_updated_at AS version_updated_at
FROM catalog c JOIN dataset_versions v USING (dataset_id)
WHERE c.name = ? AND v.version = ? AND c.missing_since IS NULL
"""

_STAGES = {
    "navigate": "navigate",
    "pick": "grasp",
    "grasp": "grasp",
    "place": "place_at",
    "open": "actuate",
    "close": "actuate",
    "press": "actuate",
}
_EPISODE_IDENTITY = ("asset_revision", "scene_id", "initial_state_sha256", "reset_sha256")
_STAGE_COLUMN = "annotation.human.subtask_stage"


def _catalog_rows(path):
    if not path.is_file():
        raise ValueError(f"Inspire catalog does not exist: {path}")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        rows = []
        for rank, source in enumerate(SOURCES, start=1):
            matches = db.execute(_ROWS, (source.name, source.version)).fetchall()
            if len(matches) > 1:
                raise ValueError(f"Ambiguous catalog version: {source.spec}")
            entry = dict(matches[0]) if matches else None
            if entry is not None:
                entry["formats"] = json.loads(entry.pop("formats_json") or "[]")
            eligible = bool(
                entry and (entry["access"], entry["state"], entry["version_state"]) == ("yes", "active", "active")
            )
            split = {"train_proposals": "pretrain", "holdout": "public_test"}.get(source.role)
            rows.append(
                {
                    "rank": rank,
                    "spec": source.spec,
                    "role": source.role,
                    "native_split": split,
                    "catalog_eligible": eligible,
                    "catalog": entry,
                }
            )
        return rows


def _parquet():
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise ValueError("Install the data extra to inspect a LeRobot Parquet sample") from error
    return parquet


def _digest_record(root, path):
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Source file escapes its declared root: {path}")
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def _task_labels(root, parquet, artifacts):
    table_path = root / "meta/tasks.parquet"
    jsonl_path = root / "meta/tasks.jsonl"
    if table_path.is_file():
        artifacts.append(_digest_record(root, table_path))
        rows = parquet.read_table(table_path).to_pylist()
    elif jsonl_path.is_file():
        artifacts.append(_digest_record(root, jsonl_path))
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    else:
        return {}
    return {row.get("task_index"): row.get("task") for row in rows if isinstance(row.get("task"), str)}


def _sample_rows(root, parquet, artifacts, limit):
    rows = {}
    closed = set()
    active = None
    for path in sorted((root / "data").rglob("*.parquet")):
        artifacts.append(_digest_record(root, path))
        reader = parquet.ParquetFile(path)
        required = {"episode_index", "frame_index", "timestamp", "observation.state", "action"}
        features = set(reader.schema_arrow.names)
        if missing := required - features:
            raise ValueError(f"{path.name} is missing Parquet fields: {', '.join(sorted(missing))}")
        columns = sorted(required | (features & {"task_index", _STAGE_COLUMN, "subtask_idx", *_EPISODE_IDENTITY}))
        for batch in reader.iter_batches(columns=columns, batch_size=1024):
            for row in batch.to_pylist():
                episode = row["episode_index"]
                if type(episode) is not int or episode < 0:
                    raise ValueError("LeRobot episode_index must be a nonnegative integer")
                if episode != active:
                    if episode in closed:
                        raise ValueError(f"Episode {episode} is not contiguous across Parquet shards")
                    if len(rows) == limit:
                        return rows
                    if active is not None:
                        closed.add(active)
                    active = episode
                rows.setdefault(episode, []).append(row)
    if not rows:
        raise ValueError(f"No sampled Parquet frames under {root / 'data'}")
    return rows


def _episode_index(root, parquet, artifacts, episodes):
    paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    remaining = set(episodes)
    selected = {}
    for path in paths:
        artifacts.append(_digest_record(root, path))
        reader = parquet.ParquetFile(path)
        names = reader.schema_arrow.names
        if "episode_index" not in names:
            raise ValueError(f"{path.name} is missing the LeRobot episode index")
        columns = [
            name
            for name in names
            if name in {"episode_index", "length", "dataset_from_index", "dataset_to_index", *_EPISODE_IDENTITY}
            or name.startswith("videos/")
        ]
        for batch in reader.iter_batches(columns=columns):
            for row in batch.to_pylist():
                episode = row.pop("episode_index")
                if episode in episodes:
                    if episode in selected:
                        raise ValueError(f"Duplicate metadata for LeRobot episode {episode}")
                    selected[episode] = row
                    remaining.remove(episode)
            if not remaining:
                return selected
    if paths:
        raise ValueError("The sampled trajectory files disagree with the available episode index")
    return {}


def _validate_episode(rows, lengths, fps):
    previous = None
    for index, row in enumerate(rows):
        if row["frame_index"] != index:
            raise ValueError("Sampled episode has missing, duplicate, or out-of-order frames")
        timestamp = row["timestamp"]
        if not isinstance(timestamp, int | float) or not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Sampled episode has an invalid timestamp")
        if previous is not None and abs(timestamp - previous - 1 / fps) > 0.5 / fps:
            raise ValueError("Sampled frame timestamps disagree with the declared frame rate")
        previous = timestamp
        for name, width in lengths.items():
            values = row[name]
            if (
                not isinstance(values, list)
                or len(values) != width
                or any(not isinstance(item, int | float) or not isfinite(item) for item in values)
            ):
                raise ValueError(f"Sampled {name} does not match its declared vector schema")


def _stage_segments(rows, tasks):
    def key(row):
        return row.get("subtask_idx"), row.get(_STAGE_COLUMN)

    result = []
    for (index, label), frames in groupby(rows, key):
        stage = tasks.get(label) if isinstance(label, int) else label
        tool = _STAGES.get(stage.strip().lower()) if isinstance(stage, str) else None
        group = list(frames)
        if tool is not None:
            result.append(
                {
                    "subtask_index": index,
                    "stage": stage,
                    "proposed_tool": tool,
                    "evidence": "subtask_annotation",
                    "first_frame": group[0]["frame_index"],
                    "last_frame": group[-1]["frame_index"],
                }
            )
    return result


def _robocasa_motion_segments(rows):
    """Find normalized commands to inspect without inferring physical outcomes."""

    def base_active(row):
        # Pinned RoboCasa convert_action maps 7:11 to base motion, including torso at index 10.
        return any(abs(value) > 0.05 for value in row["action"][7:10])

    proposals = []
    for active, group in groupby(rows, base_active):
        frames = list(group)
        if active and len(frames) >= 3:
            proposals.append(
                {
                    "first_frame": frames[0]["frame_index"],
                    "last_frame": frames[-1]["frame_index"],
                    "proposed_tool": "navigate",
                    "evidence": "base_command_span",
                }
            )
    previous = rows[0]["action"][6]
    for row in rows[1:]:
        command = row["action"][6]
        if (previous <= 0 < command) or (command < 0 <= previous):
            proposals.append(
                {
                    "first_frame": row["frame_index"],
                    "last_frame": row["frame_index"],
                    "proposed_tool": "grasp" if command > 0 else "place_at",
                    "evidence": "gripper_command_transition",
                }
            )
        previous = command
    return sorted(proposals, key=lambda item: (item["first_frame"], item["evidence"]))


def _episode_record(episode, rows, source, tasks, lengths, fps, metadata):
    _validate_episode(rows, lengths, fps)
    arrays_identity = {name: rows[0].get(name) for name in _EPISODE_IDENTITY}
    if any(row.get(name) != arrays_identity[name] for row in rows for name in _EPISODE_IDENTITY):
        raise ValueError("Episode provenance changes inside the sampled frame sequence")
    identity = {name: metadata.get(name) or arrays_identity[name] for name in _EPISODE_IDENTITY}
    length = metadata.get("length")
    if length is not None and length != len(rows):
        raise ValueError("Sampled LeRobot episode is incomplete")
    proposals = _stage_segments(rows, tasks)
    if not proposals and source.startswith("robocasa365:") and lengths["action"] == 12:
        proposals = _robocasa_motion_segments(rows)
    return {
        "source_episode": f"{source}:{episode}",
        "task": tasks.get(rows[0].get("task_index")),
        "frame_count": len(rows),
        "identity": identity,
        "indexed_video_ranges": {key: value for key, value in metadata.items() if key.startswith("videos/")},
        "proposals": proposals,
    }


def inspect_lerobot(source, root, *, limit):
    root = root.resolve()
    parquet = _parquet()
    info_path = root / "meta/info.json"
    artifacts = [_digest_record(root, info_path)]
    info = json.loads(info_path.read_text())
    provenance_path = root / "source-provenance.json"
    provenance = None
    if provenance_path.is_file():
        artifacts.append(_digest_record(root, provenance_path))
        provenance = json.loads(provenance_path.read_text())
    features = info.get("features", {})
    fps = info.get("fps")
    if not isinstance(fps, int | float) or not isfinite(fps) or fps <= 0:
        raise ValueError("LeRobot info.json must declare a positive frame rate")
    lengths = {}
    for name in ("observation.state", "action"):
        shape = features.get(name, {}).get("shape")
        if not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0:
            raise ValueError(f"LeRobot source must declare one vector shape for {name}")
        lengths[name] = shape[0]
    tasks = _task_labels(root, parquet, artifacts)
    rows = _sample_rows(root, parquet, artifacts, limit)
    index = _episode_index(root, parquet, artifacts, rows)
    return {
        "format": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "fps": fps,
        "source_provenance": provenance,
        "source_features": features,
        "artifacts": artifacts,
        "episodes": [
            _episode_record(episode, frames, source, tasks, lengths, fps, index.get(episode, {}))
            for episode, frames in rows.items()
        ],
    }


def inventory(catalog: Path, samples: dict[str, Path], *, limit: int):
    if not 1 <= limit <= 100:
        raise ValueError("Set the sample limit between 1 and 100 episodes per source")
    try:
        sources = _catalog_rows(catalog)
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Unable to read the Inspire catalog: {error}") from error
    inspected = {}
    sampleable = {"train_proposals", "importer_smoke"}
    for entry in sources:
        if (spec := entry["spec"]) not in samples:
            continue
        if entry["role"] not in sampleable or not entry["catalog_eligible"]:
            raise ValueError(f"Source is outside the eligible proposal/smoke cohort: {spec}")
        inspected[spec] = inspect_lerobot(spec, samples[spec], limit=limit)
    if missing := set(samples) - inspected.keys():
        raise ValueError(f"Unknown frozen source versions: {', '.join(sorted(missing))}")
    manifest = {"version": "rigo.household-sources/v1", "sources": sources, "samples": inspected}
    return {**manifest, "manifest_sha256": fingerprint(manifest)}
