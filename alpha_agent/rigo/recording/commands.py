"""Read, check, compare, and share Rigo episode evidence."""

from bisect import bisect_left
from collections import Counter
from datetime import datetime
from html import escape
import base64
import gzip
import json
from math import isfinite
from pathlib import Path, PurePosixPath

from .bundle import BUNDLE_VERSION, CHANNELS, EVENT_VERSION, RECORDING_LEVELS, has_private_fields, hash_file


def safe_file(directory, relative):
    """Resolve a file under an already-authorized episode directory."""
    directory = Path(directory)
    relative = PurePosixPath(relative)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Invalid artifact path")
    path = directory
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Artifact path contains a symbolic link")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read(directory, relative):
    with safe_file(directory, relative).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_trace(directory):
    """Read trace metadata. NumPy image references remain references."""
    with gzip.open(safe_file(directory, "trace.json.gz"), "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    if not isinstance(trace, list):
        raise ValueError("Expected an episode trace")
    return trace


def read_events(directory, *, incomplete=False):
    events = []
    with safe_file(directory, "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if incomplete and not line.endswith("\n"):
                break
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("Invalid event object")
            events.append(event)
    return events


def _almost_at(times, value, frame_seconds):
    index = bisect_left(times, value)
    return any(abs(times[item] - value) <= frame_seconds for item in (index - 1, index) if 0 <= item < len(times))


def _time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _validate_video(directory, events):
    errors = []
    index = _read(directory, "video/index.json")
    fps = index["fps"]
    if not _time(fps) or fps == 0 or not isinstance(index["cameras"], dict) or not index["cameras"]:
        return ["Video index has no valid camera streams or frame rate"]
    reference = None
    for camera, frames in index["cameras"].items():
        if not frames or not isinstance(camera, str) or not camera or PurePosixPath(camera).name != camera:
            errors.append(f"Invalid camera index: {camera}")
            continue
        times = [frame["sim_time_s"] for frame in frames]
        steps = [frame["sim_step"] for frame in frames]
        if (
            not all(_time(value) for value in times)
            or not all(type(step) is int and step >= 0 for step in steps)
            or any(b <= a for a, b in zip(times, times[1:]))
            or any(b <= a for a, b in zip(steps, steps[1:]))
            or any(abs((b - a) - 1 / fps) > 1 / fps + 1e-6 for a, b in zip(times, times[1:]))
            or any(frame["frame"] != number for number, frame in enumerate(frames))
        ):
            errors.append(f"Invalid frame order: {camera}")
            continue
        if reference is None:
            reference = tuple(zip(steps, times))
        elif reference != tuple(zip(steps, times)):
            errors.append(f"Camera clocks differ: {camera}")
        if not safe_file(directory, f"video/{camera}.mp4").stat().st_size:
            errors.append(f"Video is empty: {camera}")
        for event in events:
            if event["kind"] not in {"observation.captured", "execution.started", "execution.ended"}:
                continue
            value = event["sim_time_s"]
            if value is not None and not _almost_at(times, value, 1 / fps + 1e-6):
                errors.append(f"Video {camera} has no frame within one interval of event {event['seq']}")
    return errors


def validate_bundle(directory):
    """Check format, integrity, event sequencing, and video alignment."""
    directory = Path(directory)
    errors = []
    try:
        manifest = _read(directory, "manifest.json")
    except (OSError, ValueError) as error:
        return {"valid": False, "complete": False, "errors": [f"Cannot read manifest: {error}"]}
    if not isinstance(manifest, dict):
        return {"valid": False, "complete": False, "errors": ["Manifest must be an object"]}
    complete = manifest.get("complete") is True
    required = {"episode", "case", "driver", "mode", "recording", "provenance", "started", "ended", "files"}
    if (
        manifest.get("version") != BUNDLE_VERSION
        or not required <= manifest.keys()
        or type(manifest.get("complete")) is not bool
        or manifest.get("recording") not in RECORDING_LEVELS
        or not isinstance(manifest.get("case"), dict)
        or not isinstance(manifest.get("provenance"), dict)
        or (complete and not manifest.get("ended"))
    ):
        errors.append("Invalid episode manifest")
    indexed = manifest.get("files")
    if not isinstance(indexed, dict):
        errors.append("Invalid manifest file index")
        indexed = {}
    needed = {"events.jsonl", "trace.json.gz", "result.json", "evaluator-annex.json"}
    if manifest.get("recording") in {"video", "full"}:
        needed.update({"video/index.json", "state/robot.npz"})
    if complete:
        errors.extend(f"Missing required index entry: {name}" for name in sorted(needed - indexed.keys()))
        actual = {
            path.relative_to(directory).as_posix() for path in directory.rglob("*")
            if (path.is_file() or path.is_symlink()) and path != directory / "manifest.json"
        }
        errors.extend(f"Unindexed artifact: {name}" for name in sorted(actual - indexed.keys()))
    for name, metadata in indexed.items():
        try:
            path = safe_file(directory, name)
            if (not isinstance(metadata, dict) or path.stat().st_size != metadata.get("bytes")
                    or hash_file(path) != metadata.get("sha256")):
                errors.append(f"Artifact checksum or size differs: {name}")
        except (OSError, ValueError):
            errors.append(f"Missing or unsafe artifact: {name}")
    try:
        events = read_events(directory, incomplete=not complete)
    except (OSError, ValueError) as error:
        if complete or (directory / "events.jsonl").exists():
            errors.append(f"Cannot read events: {error}")
        events = []
    previous = 0.0
    event_fields = {"seq", "t_wall", "t_mono", "sim_step", "sim_time_s", "episode",
                    "request_id", "channel", "kind", "payload"}
    for index, event in enumerate(events):
        try:
            channel, kind = event["channel"], event["kind"]
            valid = (
                event_fields <= event.keys() and event["version"] == EVENT_VERSION
                and event["seq"] == index and event["episode"] == manifest.get("episode")
                and _time(event["t_mono"]) and event["t_mono"] >= previous
                and datetime.fromisoformat(event["t_wall"]).tzinfo is not None
                and kind and isinstance(kind, str) and channel in CHANNELS
                and isinstance(event["payload"], dict)
                and (event["request_id"] is None or isinstance(event["request_id"], str))
                and (event["sim_step"] is None or type(event["sim_step"]) is int and event["sim_step"] >= 0)
                and (event["sim_time_s"] is None or _time(event["sim_time_s"]))
                and (not kind.startswith("fault.") or channel == "evaluator")
                and (not kind.startswith("operator.") or channel == "operator")
                and (channel != "public" or not has_private_fields(event["payload"]))
            )
        except (KeyError, TypeError, ValueError):
            valid = False
        if valid:
            previous = event["t_mono"]
        else:
            errors.append(f"Invalid event at sequence {index}")
    if complete:
        if not events or events[0].get("kind") != "session.started" or events[-1].get("kind") != "session.finished":
            errors.append("Incomplete episode event lifecycle")
        try:
            expected = [turn["call"]["request_id"] for turn in read_trace(directory) if turn.get("call")]
            logged = iter(event.get("request_id") for event in events if event.get("kind") == "call.received")
            if not all(any(request == seen for seen in logged) for request in expected):
                errors.append("Trace requests are missing from ordered call events")
        except (KeyError, OSError, ValueError, TypeError):
            errors.append("Trace cannot be read")
        for file in ("result.json", "evaluator-annex.json"):
            try:
                if not isinstance(_read(directory, file), dict):
                    raise ValueError("Expected one JSON object")
            except (OSError, ValueError):
                errors.append(f"Cannot read {file}")
        if manifest.get("recording") in {"video", "full"}:
            try:
                errors.extend(_validate_video(directory, events))
            except (KeyError, OSError, ValueError, TypeError) as error:
                errors.append(f"Cannot check video index: {error}")
    return {"valid": not errors, "complete": complete, "errors": errors}


def inspect_bundle(directory):
    """Review available evidence even when no manifest or native result survived."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Episode directory does not exist: {directory}")
    missing, problems = [], []
    fields = {}
    sources = {
        "manifest": ("manifest.json", lambda: _read(directory, "manifest.json")),
        "result": ("result.json", lambda: _read(directory, "result.json")),
        "trace": ("trace.json.gz", lambda: read_trace(directory)),
        "events": ("events.jsonl", lambda: read_events(directory, incomplete=True)),
        "evaluator_annex": ("evaluator-annex.json", lambda: _read(directory, "evaluator-annex.json")),
    }
    for name, (filename, read) in sources.items():
        try:
            fields[name] = read()
        except FileNotFoundError:
            missing.append(filename)
        except (OSError, ValueError) as error:
            problems.append(f"Cannot read {filename}: {error}")
    manifest, result = fields.get("manifest"), fields.get("result")
    trace = fields.get("trace", ())
    events = fields.get("events", ())
    has_result = isinstance(result, dict)
    report = {
        "episode": directory.name, "version": manifest.get("version") if isinstance(manifest, dict) else "legacy",
        "complete": manifest.get("complete") is True if isinstance(manifest, dict) else has_result,
        "result": result, "reason": result.get("reason") if has_result else "missing_episode_evidence",
        "turns": [
            {"turn": ordinal, "call": turn.get("call"), "receipt": turn.get("receipt"), "decision": turn.get("decision")}
            for ordinal, turn in enumerate(trace) if isinstance(turn, dict)
        ],
        "events": dict(Counter(event["kind"] for event in events if isinstance(event.get("kind"), str))),
        "missing": missing, "errors": problems,
    }
    if not has_result and not trace and directory.parent.name == "episodes":
        parent = directory.parent.parent
        candidate = "stdout.jsonl" if parent.name == "native" else parent.name + ".jsonl"
        report["client_turns"] = _legacy_client_turns(parent.parent, candidate)
    return report


def _legacy_client_turns(directory, candidate):
    turns = []
    try:
        with safe_file(directory, candidate).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                item = event.get("item", {})
                if event.get("type") != "item.completed" or item.get("type") != "mcp_tool_call":
                    continue
                result = item.get("result") or {}
                details = result.get("structured_content") or {}
                receipt = details.get("receipt") or {}
                turns.append({"tool": item.get("tool"), "client_status": item.get("status"),
                              "receipt_status": receipt.get("status"), "reason": receipt.get("reason"),
                              "episode_finished": details.get("episode_finished")})
    except (OSError, ValueError, AttributeError):
        pass
    return turns


def export_html(directory, output=None):
    """Write a single offline HTML page with the public timeline and camera videos."""
    directory = Path(directory)
    output = Path(output) if output is not None else directory.with_name(f"{directory.name}.html")
    report = inspect_bundle(directory)
    try:
        index = _read(directory, "video/index.json")
    except (OSError, ValueError):
        index = {"cameras": {}}
    try:
        events = read_events(directory, incomplete=True)
    except (OSError, ValueError):
        events = []
    times = {}
    for event in events:
        if event.get("kind") in {"call.received", "execution.started"} and _time(event.get("sim_time_s")):
            times[event["request_id"]] = event["sim_time_s"]
    with output.open("x", encoding="utf-8") as stream:
        title = escape(f"Rigo episode {directory.name}")
        stream.write(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{title}</title><style>body{{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem}}"
            "section{display:flex;flex-wrap:wrap;gap:1rem}video{width:min(90vw,340px)}"
            "pre{white-space:pre-wrap;overflow-wrap:anywhere}details{padding:.5rem}</style>"
            f"<h1>{title}</h1><section>"
        )
        for camera in index["cameras"]:
            try:
                path = safe_file(directory, f"video/{camera}.mp4")
            except (OSError, ValueError):
                continue
            stream.write(f"<div><p>{escape(camera)}</p><video controls preload=\"metadata\" src=\"data:video/mp4;base64,")
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(3 * 256 * 1024), b""):
                    stream.write(base64.b64encode(chunk).decode("ascii"))
            stream.write('"></video></div>')
        stream.write("</section>")
        turns = report.pop("turns")
        stream.write(f'<details open><summary>Episode result</summary><pre>{escape(json.dumps(report, indent=2))}</pre></details>')
        for turn in turns:
            call = turn.get("call") or {}
            label = escape(f"Turn {turn['turn'] + 1} {call.get('tool', '')}")
            stream.write(f"<details><summary>{label}</summary>")
            stamp = times.get(call.get("request_id"))
            if stamp is not None and index["cameras"]:
                stream.write(f'<button type="button" data-time="{stamp}">Seek cameras to turn</button>')
            stream.write(f"<pre>{escape(json.dumps(turn, indent=2))}</pre></details>")
        if times and index["cameras"]:
            stream.write("<script>document.addEventListener('click',event=>{const time=event.target.dataset.time;"
                         "if(time!==undefined)for(const video of document.querySelectorAll('video'))"
                         "video.currentTime=Number(time);});</script>")
        stream.write("</html>")
    return output


def _receipt_comparison(receipt):
    execution = receipt.get("execution", {})
    return {
        **{key: receipt.get(key) for key in ("status", "reason", "observation_id", "verdicts", "verification", "proposal")},
        "execution": {key: execution.get(key) for key in ("controls", "stop", "interventions", "scale")},
    }


def compare_replay(original_turns, replay_turns):
    """Compare receipt semantics and ignore runtime-specific timing and budgets."""
    original = [turn for turn in original_turns if turn.get("call") is not None]
    replay = [turn for turn in replay_turns if turn.get("call") is not None]
    first = next((
        index for index, (expected, actual) in enumerate(zip(original, replay))
        if _receipt_comparison(expected["receipt"]) != _receipt_comparison(actual["receipt"])
    ), None)
    if first is None and len(original) != len(replay):
        first = min(len(original), len(replay))
    return {"deterministic": first is None, "first_different_turn": first,
            "original_calls": len(original), "replay_calls": len(replay)}
