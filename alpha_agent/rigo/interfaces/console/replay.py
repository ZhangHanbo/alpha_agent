"""Read recorded episodes without altering the source run directory."""

from __future__ import annotations

import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np
from PIL import Image


_ARRAY = re.compile(r"a[0-9]+\Z")


def contained(root: Path, name: str) -> Path:
    """Resolve an existing root-relative path without traversing a symlink."""
    path = Path(name)
    if path.is_absolute() or "\\" in name or any(part == ".." for part in path.parts):
        raise FileNotFoundError(name)
    result = root
    for part in path.parts:
        result /= part
        if result.is_symlink():
            raise FileNotFoundError(name)
    if not result.exists():
        raise FileNotFoundError(name)
    return result


def _read(directory: Path, name: str, default=None):
    try:
        with contained(directory, name).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (FileNotFoundError, IsADirectoryError, json.JSONDecodeError):
        return default


def trace(directory: Path) -> list[dict]:
    try:
        with gzip.open(contained(directory, "trace.json.gz"), "rt", encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, list) else []
    except (FileNotFoundError, OSError, EOFError, json.JSONDecodeError):
        return []


def events(directory: Path, *, after=-1, evaluator=False) -> list[dict]:
    records = []
    try:
        with contained(directory, "events.jsonl").open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(line)
                except (UnicodeError, json.JSONDecodeError):
                    continue
                if not isinstance(event, dict) or type(event.get("seq")) is not int:
                    continue
                if event["seq"] > after and (event.get("channel") in {"public", "operator"} or evaluator):
                    records.append(event)
    except (FileNotFoundError, IsADirectoryError):
        pass
    return records


def _episodes(directory: Path) -> list[Path]:
    try:
        children = contained(directory, "episodes").iterdir()
        return sorted(child for child in children if not child.is_symlink() and child.is_dir())
    except (FileNotFoundError, NotADirectoryError):
        return []


def _legacy_case(directory: Path, index: int) -> str | None:
    protocol = _read(directory, "protocol.json", {})
    cases = protocol.get("ordered_cases", protocol.get("cases", [])) if isinstance(protocol, dict) else []
    if index < len(cases) and isinstance(cases[index], dict):
        return cases[index].get("id", cases[index].get("case_id"))
    return None


def _episode_row(directory: Path, child: Path, index: int, *, enrich=False) -> dict:
    manifest = _read(child, "manifest.json", {})
    result = _read(child, "result.json", {})
    case = manifest.get("case", {})
    case_id = manifest.get("case_id") or (case.get("id") if isinstance(case, dict) else case)
    row = {
        "episode": child.name,
        "case_id": result.get("case_id") or case_id or _legacy_case(directory, index),
        "status": result.get("status")
        or ("incomplete" if manifest.get("ended") else "recording" if manifest else "missing_episode_evidence"),
        "reason": result.get("reason"),
        "complete": manifest.get("complete", bool(result)),
        "success": (result.get("score") or {}).get("success"),
    }
    if (result.get("score") or {}).get("scored") is False:
        row.update(success=None, score={"scored": False})
    if enrich:
        faults = case.get("faults", ()) if isinstance(case, dict) else ()
        row["faults"] = sorted(
            {fault["kind"] for fault in faults if isinstance(fault, dict) and isinstance(fault.get("kind"), str)}
        )
        if isinstance(case, dict) and case.get("condition") == "forced_miss" and "grasp_miss" not in row["faults"]:
            row["faults"].append("grasp_miss")
        row["verdicts"] = sorted(
            {
                verdict["decision"]
                for turn in trace(child)
                if isinstance(turn, dict)
                for verdict in (turn.get("receipt") or {}).get("verdicts", ())
                if isinstance(verdict, dict) and isinstance(verdict.get("decision"), str)
            }
        )
    return row


def _compare_rows(directory, rows, other):
    from ...app.evaluation import compare_episode_identities

    candidates = {}
    for row in run_detail(other)["episodes"]:
        if row["case_id"]:
            candidates.setdefault(row["case_id"], []).append(row)
    for row in rows:
        matched = candidates.get(row["case_id"], [])
        if len(matched) > 1:
            row["comparison_error"] = "Multiple episodes share this case ID"
        if len(matched) != 1:
            continue
        peer = matched[0]
        identity = compare_episode_identities(
            _read(directory / "episodes" / row["episode"], "manifest.json", {}),
            _read(other / "episodes" / peer["episode"], "manifest.json", {}),
        )
        row["comparison"] = {**peer, **identity}


def run_detail(directory: Path, *, enrich=False, compare=None) -> dict:
    summary = _read(directory, "summary.json", {})
    rows = [
        _episode_row(directory, episode, index, enrich=enrich) for index, episode in enumerate(_episodes(directory))
    ]
    if compare is not None:
        _compare_rows(directory, rows, compare)
    missing = []
    for row in summary.get("cases", []):
        if not isinstance(row, dict) or row.get("status") != "missing_episode_evidence":
            continue
        case_id = row.get("case_id")
        if not isinstance(case_id, str):
            continue
        try:
            child = contained(directory, case_id)
        except FileNotFoundError:
            child = None
        missing.append({"case_id": case_id, "status": row["status"], "run_suffix": child.name if child else None})
    return {"summary": summary, "episodes": rows, "missing_cases": missing}


def runs(root: Path) -> list[dict]:
    entries = []
    for directory, children, files in os.walk(root, followlinks=False):
        path = Path(directory)
        name = path.relative_to(root).as_posix()
        has_episodes = "episodes" in children
        children[:] = sorted(
            child
            for child in children
            if not child.startswith(".") and child != "episodes" and not (path / child).is_symlink()
        )
        if path != root and (path / ".git").exists():
            children.clear()
        if not has_episodes and {"summary.json", "protocol.json", "run.json"}.isdisjoint(files):
            continue
        details = run_detail(path)
        if not details["episodes"] and not details["summary"] and "run.json" not in files:
            continue
        entries.append(
            {
                "run": name,
                "episodes": len(details["episodes"]),
                "missing": len(details["missing_cases"]),
                "updated_ns": path.stat().st_mtime_ns,
            }
        )
    return sorted(entries, key=lambda row: (-row["updated_ns"], row["run"]))


def _array_ref(value) -> str | None:
    if isinstance(value, dict):
        reference = value.get("ndarray")
        if isinstance(reference, str) and _ARRAY.fullmatch(reference):
            return reference
    return None


def jpeg(value) -> bytes:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[2] not in {3, 4}:
        raise ValueError("Expected RGB camera frame")
    image = Image.fromarray(array[:, :, :3].astype(np.uint8, copy=False))
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=85)
    return stream.getvalue()


def frame(directory: Path, reference: str) -> bytes:
    if not _ARRAY.fullmatch(reference):
        raise FileNotFoundError(reference)
    with np.load(contained(directory, "arrays.npz"), allow_pickle=False) as archive:
        if reference not in archive:
            raise FileNotFoundError(reference)
        return jpeg(archive[reference])


def _asset(endpoint: str, run: str, episode: str, **query) -> str:
    return f"/api/{endpoint}?{urlencode({'run': run, 'episode': episode, **query})}"


def _turns(directory: Path, run: str, episode: str) -> list[dict]:
    result = []
    for index, turn in enumerate(trace(directory)):
        if not isinstance(turn, dict):
            continue
        observation = turn.get("observation") or {}
        cameras = observation.get("cameras") or {}
        frames = {
            name: _asset("frame", run, episode, frame=ref)
            for name, camera in cameras.items()
            if isinstance(camera, dict) and (ref := _array_ref(camera.get("rgb")))
        }
        sample = turn.get("sample")
        result.append(
            {
                "index": index,
                "call": turn.get("call"),
                "decision": turn.get("decision"),
                "decision_source": turn.get("decision_source"),
                "receipt": turn.get("receipt"),
                "observation": {key: observation.get(key) for key in ("id", "instruction", "robot")},
                "belief_revision": turn.get("belief_revision"),
                "timing": turn.get("timing"),
                "frames": frames,
                "agent": {key: sample[key] for key in ("text", "response", "latency_s") if key in sample}
                if isinstance(sample, dict)
                else None,
            }
        )
    return result


def _legacy_messages(runs_root: Path, directory: Path) -> list[dict]:
    # v0.1 campaigns put the client streams beside each case directory.
    targets = []
    run_dir = directory.parent.parent
    if run_dir != runs_root:
        targets.append((run_dir.parent, f"{run_dir.name}.jsonl"))
    if run_dir.parent != runs_root and run_dir.name == "native":
        targets.append((run_dir.parent, "stdout.jsonl"))
    output = []
    for parent, name in targets:
        try:
            with contained(parent, name).open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    item = event.get("item") or {}
                    if event.get("type") == "item.completed" and item.get("type") in {
                        "agent_message",
                        "reasoning",
                        "error",
                        "mcp_tool_call",
                    }:
                        output.append(
                            {
                                "type": item["type"],
                                "text": item.get("text"),
                                "tool": item.get("tool"),
                                "status": item.get("status"),
                                "error": item.get("error"),
                            }
                        )
        except (FileNotFoundError, IsADirectoryError):
            continue
    return output


def _videos(directory: Path, run: str, episode: str) -> dict:
    try:
        paths = contained(directory, "video").glob("*.mp4")
    except FileNotFoundError:
        return {}
    return {
        path.stem: _asset("video", run, episode, camera=path.stem)
        for path in sorted(paths)
        if path.is_file() and not path.is_symlink()
    }


def episode_detail(root: Path, directory: Path, run: str, episode: str, *, evaluator=False) -> dict:
    manifest = _read(directory, "manifest.json", {})
    result = _read(directory, "result.json", {})
    videos = _videos(directory, run, episode)
    details = {key: manifest.get(key) for key in ("complete", "driver", "mode", "schema", "version", "ended")}
    if (result.get("score") or {}).get("scored") is False:
        details["instruction"] = manifest.get("case", {}).get("instruction")
    return {
        "manifest": details,
        "result": result,
        "turns": _turns(directory, run, episode),
        "videos": videos,
        "video_index": _read(directory, "video/index.json", {}) if videos else {},
        "events": events(directory, evaluator=evaluator),
        "legacy_messages": _legacy_messages(root, directory),
        "evaluator": _read(directory, "evaluator-annex.json", {}) if evaluator else None,
    }
