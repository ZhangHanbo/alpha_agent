"""Read and write the versioned supervised demonstration dataset."""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
import re

from ..core.digest import fingerprint
from ..drivers.vlm.parsing import answer_for
from ..core.images import rgb_image
from ..recording.artifacts import read_json
from ..recording.bundle import hash_file, has_private_fields
from ..recording.commands import safe_file
from ..recording.sample_store import TraceStore
from ..core.jsonio import write_json_artifact


DATASET_VERSION = "rigo.dataset/v1"
DATASET_MANIFEST = "manifest.json"
OBSERVATION_KEYS = ("id", "instruction", "proprio", "robot", "focus_camera", "rigo_context")


def artifact_record(path):
    return {"sha256": hash_file(path), "bytes": path.stat().st_size}


def _checked_file(root, relative, expected):
    path = safe_file(root, relative)
    if artifact_record(path) != expected:
        raise ValueError("Artifact checksum or size differs")
    return path


def read_object(path):
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def demonstration_row_path(case_id):
    return f"demonstrations/{sha256(case_id.encode()).hexdigest()}.json"


def pack_observation(observation, store):
    """Store RGB out of line while preserving the policy's camera order."""
    return {
        **{key: observation[key] for key in OBSERVATION_KEYS if key in observation},
        "cameras": [
            {"name": name, "rgb": store.image(rgb_image(camera["rgb"])), "frame": camera.get("frame")}
            for name, camera in observation.get("cameras", {}).items()
        ],
    }


def unpack_observation(observation, store):
    """Load the ordered RGB arrays used to render the policy prompt."""
    return {
        **observation,
        "cameras": {
            camera["name"]: {"rgb": store.read_image(camera["rgb"]), "frame": camera["frame"]}
            for camera in observation["cameras"]
        },
    }


def write_demonstration(root, case_id, turns, *, tools=None, context_turns=0):
    """Export one verified demonstration without the adapter's evaluator-only state."""
    root = Path(root)
    episodes = root / "demonstrations"
    episodes.mkdir(parents=True, exist_ok=True)
    store = TraceStore(root)
    episode = []
    for turn in turns:
        schema = turn.get("tools", tools)
        if schema is None:
            raise ValueError("SFT demonstrations require the exact policy tool schemas")
        receipt = turn.get("receipt")
        if receipt is not None and not receipt.get("contract"):
            receipt = {
                key: receipt[key]
                for key in ("status", "controls", "reason", "evidence", "observation_id")
                if key in receipt
            }
        record = {
            "observation": pack_observation(turn["observation"], store),
            "tools": list(schema),
            "response": answer_for(turn["call"]),
            "call": turn["call"],
            "receipt": receipt,
        }
        thinking = turn.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            record["thinking"] = thinking.strip()
        episode.append(record)
    if not episode:
        raise ValueError("SFT demonstrations must contain at least one turn")
    if type(context_turns) is not int or not 0 <= context_turns < len(episode):
        raise ValueError("The demonstration must retain a supervised turn after its context")
    if not turns[0].get("contract") and any(turn["tools"] != episode[0]["tools"] for turn in episode):
        raise ValueError("The resolved policy tool schema changed within a demonstration")
    path = root / demonstration_row_path(case_id)
    if path.exists():
        raise FileExistsError(f"Demonstration already recorded for {case_id}")
    row = {"version": 1, "case_id": case_id, "turns": episode}
    if context_turns:
        row["context_turns"] = context_turns
    write_json_artifact(path, row, exclusive=True)
    return path


def read_demonstration_row(path, case_id=None):
    data = read_object(path)
    if (
        data.get("version") != 1
        or not isinstance(data.get("case_id"), str)
        or not data["case_id"]
        or (case_id is not None and data["case_id"] != case_id)
        or not isinstance(data.get("turns"), list)
        or not data["turns"]
        or not _valid_context(data.get("context_turns", 0), len(data["turns"]))
    ):
        raise ValueError("Invalid SFT demonstration")
    return data


def image_references(turns):
    paths = set()
    for turn in turns:
        if (
            has_private_fields(turn)
            or turn["response"] != answer_for(turn["call"])
            or not isinstance(turn["tools"], list)
            or not turn["tools"]
            or not isinstance(turn["observation"].get("instruction"), str)
        ):
            raise ValueError("Invalid policy-visible demonstration turn")
        cameras = turn["observation"]["cameras"]
        if not isinstance(cameras, list) or not cameras or len({camera["name"] for camera in cameras}) != len(cameras):
            raise ValueError("Missing or duplicate turn cameras")
        for camera in cameras:
            reference = camera["rgb"]
            if not isinstance(reference, str) or not re.fullmatch(r"images/[0-9a-f]{64}\.png", reference):
                raise ValueError("Invalid demonstration image reference")
            paths.add(reference)
    return sorted(paths)


class _Episodes(Sequence):
    def __init__(self, root, entries):
        self.root = root
        self.entries = tuple(entries)
        self.turn_counts = tuple(entry["turns"] for entry in self.entries)
        self.context_counts = tuple(entry.get("context_turns", 0) for entry in self.entries)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        entry = self.entries[index]
        path = _checked_file(self.root, entry["path"], entry["artifact"])
        row = read_demonstration_row(path, entry["case_id"])
        turns = row["turns"]
        if len(turns) != entry["turns"] or row.get("context_turns", 0) != self.context_counts[index]:
            raise ValueError("SFT turn count differs from its index")
        return turns


def _valid_context(count, turns):
    return type(count) is int and 0 <= count < turns


def _prepared_entries(root, manifest):
    if manifest.get("version") != DATASET_VERSION:
        raise ValueError("Unsupported Rigo dataset manifest")
    digest = manifest.get("dataset_sha256")
    if digest != fingerprint({key: value for key, value in manifest.items() if key != "dataset_sha256"}):
        raise ValueError("Prepared dataset manifest checksum differs")
    entries, artifacts = manifest["index"], manifest["artifacts"]
    case_ids, indexed = set(), set()
    verified = []
    for entry in entries:
        case_id, relative, turns = entry["case_id"], entry["path"], entry["turns"]
        if (
            case_id in case_ids
            or relative != demonstration_row_path(case_id)
            or type(turns) is not int
            or not _valid_context(entry.get("context_turns", 0), turns)
        ):
            raise ValueError("Invalid Rigo dataset index")
        case_ids.add(case_id)
        indexed.add(relative)
        verified.append({**entry, "artifact": artifacts[relative]})
    if indexed != {path for path in artifacts if path.startswith("demonstrations/")}:
        raise ValueError("Prepared dataset rows and artifact index differ")
    for relative, expected in artifacts.items():
        path = _checked_file(root, relative, expected)
        if relative not in indexed and (
            not re.fullmatch(r"images/[0-9a-f]{64}\.png", relative) or path.stem != expected["sha256"]
        ):
            raise ValueError("Invalid content-addressed image in the prepared manifest")
    return verified, digest


def _legacy_entries(root):
    digest, entries, cases = sha256(), [], set()
    for path in sorted((root / "demonstrations").glob("*.json")):
        raw = path.read_bytes()
        digest.update(raw)
        data = read_demonstration_row(path)
        case_id = data["case_id"]
        if case_id in cases:
            raise ValueError(f"Invalid SFT demonstration {path}")
        cases.add(case_id)
        entries.append(
            {
                "case_id": case_id,
                "turns": len(data["turns"]),
                "context_turns": data.get("context_turns", 0),
                "path": path.relative_to(root).as_posix(),
                "artifact": {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)},
            }
        )
    return entries, digest.hexdigest()


def read_demonstrations(root):
    """Open a checked prepared dataset or a digest-compatible legacy demonstration root."""
    root = Path(root)
    manifest = root / DATASET_MANIFEST
    try:
        if manifest.exists() or manifest.is_symlink():
            entries, digest = _prepared_entries(root, read_object(safe_file(root, DATASET_MANIFEST)))
        else:
            entries, digest = _legacy_entries(root)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot verify demonstrations in {root}: {error}") from error
    if not entries:
        raise ValueError(f"No verified demonstrations in {root}")
    return _Episodes(root, entries), digest, TraceStore(root)
