"""Admit replay-verified Rigo demonstrations into a prepared dataset."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from ..contracts import CONTRACT_VERSION, ToolCall
from ..core.digest import fingerprint as _digest
from ..contracts.faults import fault_schedule_digest
from ..contracts.open_task import OPEN_TABLETOP_TASK
from ..recording import read_events, read_trace, validate_bundle
from ..recording.bundle import hash_file, has_private_fields, public_value, write_json
from ..recording.commands import safe_file
from .dataset import (
    DATASET_VERSION,
    DATASET_MANIFEST,
    OBSERVATION_KEYS,
    artifact_record,
    image_references,
    read_object,
    read_demonstration_row,
    demonstration_row_path,
)
from .demonstrations import export_demonstration
from .teacher_evidence import TEACHER_DRIVERS, TEACHER_PROOF, verify_teacher_proof


ADMISSION_VERSION = "rigo.demonstration-admission/v1"
_DEMONSTRATORS = frozenset({"oracle", "scripted"})
_PROVENANCE = ("contract", "tool_profile_sha256", "case_identity_sha256", "prompt_sha256")
_RECEIPT_KEYS = (
    "contract",
    "request_id",
    "status",
    "reason",
    "verdicts",
    "execution",
    "verification",
    "claims",
    "observation_id",
    "state",
    "budgets",
    "proposal",
    "tool_availability",
)


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _sidecar_path(row_name):
    return f"admission/{row_name}"


def _native_success(result):
    score = result.get("score")
    return (
        result.get("status") == "completed"
        and isinstance(score, dict)
        and score.get("scored") is not False
        and score.get("success") is True
        and result.get("reason") not in {"operator_stop", "host_eof", "host_error", "client_eof"}
    )


def _provenance(value):
    if value.get("contract") != CONTRACT_VERSION or not all(_sha256(value.get(key)) for key in _PROVENANCE[1:]):
        raise ValueError("Missing Rigo tool, reset, or prompt provenance")
    return {key: value[key] for key in _PROVENANCE}


def write_replay_admission(dataset, case, result, demonstration, *, simulator, bundle=None):
    """Bind a collection export to its verified native replay and source digest."""
    dataset, demonstration = Path(dataset), Path(demonstration)
    case_id = case["id"]
    if (
        case.get("partition", case.get("split")) != "train"
        or result.get("case_id") != case_id
        or not _native_success(result)
        or result.get("demonstration_replay", {}).get("verified") is not True
        or not isinstance(simulator, dict)
        or not simulator
        or demonstration.absolute() != (dataset / demonstration_row_path(case_id)).absolute()
    ):
        raise ValueError("Replay admission requires a verified native training demonstration")
    value = {
        "version": ADMISSION_VERSION,
        "case": case,
        "demonstration": artifact_record(demonstration),
        "replay_verified": True,
        "native_success": True,
        "simulator": simulator,
        **_provenance(result),
    }
    if bundle is not None:
        value["bundle_manifest"] = artifact_record(safe_file(Path(bundle), "manifest.json"))
    path = dataset / _sidecar_path(demonstration.name)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, value)
    return path


class _Rejected(ValueError):
    pass


def _train_case(recorded, catalog):
    if isinstance(recorded, dict) and recorded.get("task_id") == OPEN_TABLETOP_TASK:
        raise _Rejected("unscored_open_task")
    if not isinstance(recorded, dict) or recorded.get("partition", recorded.get("split")) != "train":
        raise _Rejected("held_out_case")
    case_id = recorded.get("id")
    expected = catalog.get(case_id) if isinstance(case_id, str) else None
    if expected is None:
        raise _Rejected("unknown_train_case")
    if "partition" not in recorded and recorded.get("split") == "train" and expected.get("partition") == "train":
        recorded = {**recorded, "partition": "train"}
    if _digest(recorded) != _digest(expected):
        raise _Rejected("case_identity_mismatch")
    return expected


def _read_public_trace(directory):
    turns = read_trace(directory)
    with np.load(safe_file(directory, "arrays.npz"), allow_pickle=False) as arrays:
        return [_public_turn(turn, arrays) for turn in turns]


def _array(reference, arrays):
    if (
        not isinstance(reference, dict)
        or set(reference) != {"ndarray"}
        or not isinstance(reference["ndarray"], str)
        or not re.fullmatch(r"a[0-9]+", reference["ndarray"])
    ):
        raise ValueError("Invalid turn array reference")
    return arrays[reference["ndarray"]]


def _restore_values(value, arrays):
    if isinstance(value, dict):
        if set(value) == {"ndarray"}:
            array = _array(value, arrays)
            if array.dtype.kind not in "buif" or not np.isfinite(array).all():
                raise ValueError("Invalid numeric public turn array")
            return array.tolist()
        return {key: _restore_values(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_values(item, arrays) for item in value]
    return value


def _public_turn(turn, arrays):
    if turn.get("contract") != CONTRACT_VERSION:
        raise ValueError("Unexpected Rigo turn contract")
    observed = turn["observation"]
    values = public_value({key: observed[key] for key in OBSERVATION_KEYS if key in observed})
    observation = _restore_values(values, arrays)
    if not isinstance(observation.get("id"), str) or not isinstance(observation.get("instruction"), str):
        raise ValueError("Invalid public observation")
    cameras = {}
    for name, camera in observed["cameras"].items():
        rgb = _array(camera["rgb"], arrays)
        if not name or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Invalid turn RGB array")
        cameras[name] = {"rgb": rgb, "frame": _restore_values(public_value(camera.get("frame")), arrays)}
    if not cameras:
        raise ValueError("No policy camera evidence")
    observation["cameras"] = cameras
    tools = turn["tools"]
    if not isinstance(tools, list) or not tools or has_private_fields(tools):
        raise ValueError("Invalid public tool schema")
    call = turn["call"]
    if call is not None:
        if has_private_fields(call):
            raise ValueError("Private fields in the recorded tool call")
        call = ToolCall.from_dict(call).to_dict()
    elif turn.get("decision") != "finish" or turn.get("decision_source") != "declared":
        raise ValueError("A missing tool call is not an explicit finish target")
    receipt = turn["receipt"]
    if not isinstance(receipt, dict) or receipt.get("contract") != CONTRACT_VERSION:
        raise ValueError("Invalid public tool receipt")
    public_receipt = public_value({key: receipt[key] for key in _RECEIPT_KEYS if key in receipt})
    prepared = {
        "contract": CONTRACT_VERSION,
        "observation": observation,
        "tools": tools,
        "call": call,
        "receipt": _restore_values(public_receipt, arrays),
    }
    if isinstance(turn.get("thinking"), str):
        prepared["thinking"] = turn["thinking"]
    return prepared


def _read_bundle(directory, catalog):
    manifest = read_object(safe_file(directory, "manifest.json"))
    case = _train_case(manifest.get("case"), catalog)
    if manifest.get("complete") is not True:
        raise _Rejected("incomplete_bundle")
    teacher = manifest.get("driver") in TEACHER_DRIVERS and (directory / TEACHER_PROOF).exists()
    if not teacher and manifest.get("driver") not in _DEMONSTRATORS:
        raise _Rejected("unsupported_demonstrator")
    if manifest.get("recording") == "off":
        raise _Rejected("missing_turn_images")
    if not validate_bundle(directory)["valid"]:
        raise _Rejected("invalid_bundle_checksum_or_format")
    provenance = manifest["provenance"]
    if (
        provenance.get("step_mode")
        or manifest.get("mode") == "supervised"
        or any(
            event["channel"] == "operator"
            or event["kind"].startswith("approval.")
            or event["kind"] == "fault.scheduled"
            for event in read_events(directory)
        )
    ):
        raise _Rejected("mediated_bundle")
    result = read_object(safe_file(directory, "result.json"))
    annex = read_object(safe_file(directory, "evaluator-annex.json"))
    if (
        not _native_success(result)
        or result.get("case_id") != case["id"]
        or annex.get("case_id") != case["id"]
        or annex.get("status") != "completed"
        or annex.get("native_score") != result["score"]
    ):
        raise _Rejected("native_success_not_verified")
    if annex.get("fault_schedule_sha256") != fault_schedule_digest(case):
        raise _Rejected("case_identity_mismatch")
    simulator = provenance.get("simulator")
    if not isinstance(simulator, dict) or not simulator or _provenance(result) != _provenance(provenance):
        raise _Rejected("bundle_provenance_mismatch")
    try:
        history = _read_public_trace(directory)
        if not history:
            raise ValueError("Empty episode")
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise _Rejected("invalid_public_trace") from error
    source_result = {**result, "history": history, "evaluator_annex": annex}
    if teacher:
        try:
            source_result["teacher_proof"] = verify_teacher_proof(directory, manifest, manifest["case"], source_result)
        except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
            raise _Rejected("invalid_teacher_proof") from error
        if case.get("parent_case_id") is not None and case["parent_case_id"] not in catalog:
            raise _Rejected("unknown_train_parent")
    return case, source_result, manifest


def read_teacher_parents(root, parent_ids):
    """Read qualified nominal teacher bundles needed by a recovery run."""
    root = Path(root)
    parents = {}
    for path in sorted((root / "episodes").glob("*/manifest.json")):
        manifest = read_object(safe_file(path.parent, "manifest.json"))
        case = manifest.get("case", {})
        case_id = case.get("id")
        if case_id not in parent_ids or not (path.parent / TEACHER_PROOF).is_file():
            continue
        if case_id in parents:
            raise ValueError(f"Duplicate verified parent {case_id!r}")
        case, result, manifest = _read_bundle(path.parent, {case_id: case})
        if "teacher_proof" not in result or case.get("parent_case_id") or case.get("faults"):
            raise ValueError(f"Recovery parent {case_id!r} must be a qualified nominal Codex demonstration")
        parents[case_id] = (case, result, manifest["provenance"], artifact_record(path)["sha256"])
    missing = parent_ids - parents.keys()
    if missing:
        raise ValueError(f"Missing qualified nominal Codex demonstrations: {', '.join(sorted(missing))}")
    return parents


def _teacher_training_result(result):
    """Retain typed targets and public outcomes without free-form client reasoning."""
    replayed = []
    for original in result["history"]:
        row = {key: value for key, value in original.items() if key != "thinking"}
        call = row.get("call")
        if call and "note" in (intent := call.get("intent", {})):
            row["call"] = {**call, "intent": {key: value for key, value in intent.items() if key != "note"}}
        replayed.append(row)
    return {**result, "history": replayed}


def _read_export(root, row, catalog):
    try:
        sidecar = safe_file(root, _sidecar_path(row.name))
    except FileNotFoundError as error:
        raise _Rejected("missing_replay_admission") from error
    admission = read_object(sidecar)
    case = _train_case(admission.get("case"), catalog)
    simulator = admission.get("simulator")
    if (
        admission.get("version") != ADMISSION_VERSION
        or admission.get("native_success") is not True
        or admission.get("replay_verified") is not True
        or not isinstance(simulator, dict)
        or not simulator
    ):
        raise _Rejected("invalid_replay_admission")
    _provenance(admission)
    if row != root / demonstration_row_path(case["id"]) or artifact_record(row) != admission.get("demonstration"):
        raise _Rejected("export_checksum_mismatch")
    return case, admission, sidecar


def _copy_export(root, row, destination, case_id, expected):
    from PIL import Image

    refs = image_references(read_demonstration_row(row, case_id)["turns"])
    verified = []
    for reference in refs:
        source = safe_file(root, reference)
        if hash_file(source) != source.stem:
            raise _Rejected("export_image_checksum_mismatch")
        with Image.open(source) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError("Invalid exported RGB image")
            image.verify()
        verified.append((source, reference))
    for source, reference in verified:
        target = destination / reference
        if not target.exists():
            shutil.copyfile(source, target)
            if hash_file(target) != target.stem:
                target.unlink()
                raise _Rejected("export_image_checksum_mismatch")
    target = destination / demonstration_row_path(case_id)
    shutil.copyfile(row, target)
    if artifact_record(target) != expected:
        target.unlink()
        raise _Rejected("export_checksum_mismatch")
    return target


@dataclass(frozen=True)
class _Candidate:
    kind: str
    root: Path
    path: Path

    @property
    def label(self):
        return f"{self.root.name}/{self.path.name}"

    @property
    def source_file(self):
        relative = "manifest.json" if self.kind == "bundle" else self.path.relative_to(self.root)
        return safe_file(self.path if self.kind == "bundle" else self.root, relative)


def _candidates(source):
    if (source / "manifest.json").exists() and (source / "events.jsonl").exists():
        yield _Candidate("bundle", source.parent, source)
        return
    dataset = source / "dataset" if (source / "dataset" / "demonstrations").is_dir() else source
    rows = sorted((dataset / "demonstrations").glob("*.json"))
    episodes = sorted((source / "episodes").glob("*/manifest.json"))
    if rows and ((dataset / "admission").is_dir() or not episodes):
        for row in rows:
            yield _Candidate("export", dataset, row)
    else:
        for manifest in episodes:
            yield _Candidate("bundle", source, manifest.parent)


def _replay_candidate(case, result, manifest, replay_bundle, student_replay):
    if replay_bundle is None:
        raise _Rejected("native_replay_required")
    try:
        verified = replay_bundle(case, result, manifest)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        raise _Rejected("native_replay_error") from error
    if verified is not True:
        raise _Rejected("native_replay_mismatch")
    if not _uses_known_scene_plan(result, manifest):
        return result
    if student_replay is None:
        raise _Rejected("student_profile_required")
    try:
        student = student_replay(case, result, manifest)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        raise _Rejected("student_replay_error") from error
    if student is None or not _native_success(student):
        raise _Rejected("student_replay_mismatch")
    return student


def _uses_known_scene_plan(result, manifest):
    if result.get("teacher_proof", {}).get("teacher", {}).get("driver") == "pddlstream":
        return True
    return bool(manifest.get("provenance", {}).get("simulator", {}).get("task_solver_lock")) and any(
        turn["call"] and turn["call"]["tool"] == "plan_task" for turn in result["history"]
    )


def _admit_candidate(item, staging, catalog, admitted, rejected, replay_bundle, student_replay):
    source = {"kind": item.kind, "source": item.label}
    case_id = None
    try:
        source.update(artifact_record(item.source_file))
        if item.kind == "export":
            case, provenance, sidecar = _read_export(item.root, item.path, catalog)
            source["admission"] = artifact_record(sidecar)
            simulator = provenance["simulator"]
        else:
            case, result, manifest = _read_bundle(item.path, catalog)
            provenance = result
            simulator = manifest["provenance"]["simulator"]
            if proof := result.get("teacher_proof"):
                source["teacher_proof"] = artifact_record(safe_file(item.path, TEACHER_PROOF))
                source["teacher"] = proof["teacher"]
                reset = manifest["provenance"].get("realized_reset_sha256")
                if not proof.get("recovery") and _sha256(reset):
                    runtime = manifest["provenance"].get("runtime_identity_sha256") or simulator
                    source["reset_group_sha256"] = _digest({"reset": reset, "simulator": runtime})
        case_id = case["id"]
        if case_id in admitted:
            raise _Rejected("duplicate_case")
        if reset_group := source.get("reset_group_sha256"):
            if any(entry["source"].get("reset_group_sha256") == reset_group for entry in admitted.values()):
                raise _Rejected("duplicate_native_reset")
        if item.kind == "export":
            row = _copy_export(item.root, item.path, staging, case_id, provenance["demonstration"])
        else:
            target = _replay_candidate(case, result, manifest, replay_bundle, student_replay)
            if target is not result:
                provenance = target
                source["student_tool_profile_sha256"] = target["tool_profile_sha256"]
            context_turns = 0
            if proof := result.get("teacher_proof"):
                if recovery := proof.get("recovery"):
                    source["recovery"] = recovery
                    context_turns = recovery["context_turns"]
                target = _teacher_training_result(target)
            row = export_demonstration(staging, case_id, target, context_turns=context_turns)
        data = read_demonstration_row(row, case_id)
        admitted[case_id] = {
            "case_id": case_id,
            "case_sha256": _digest(case),
            "native_split": case.get("native_split", case.get("split")),
            "turns": len(data["turns"]),
            "path": row.relative_to(staging).as_posix(),
            "source": source,
            "simulator": simulator,
            **_provenance(provenance),
        }
        if context_turns := data.get("context_turns"):
            admitted[case_id]["context_turns"] = context_turns
    except _Rejected as error:
        rejected.append({**source, "case_id": case_id, "reason": str(error)})
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        rejected.append({**source, "case_id": case_id, "reason": "invalid_source_artifact"})


def _prune_recovery_orphans(staging, admitted, rejected):
    for case_id, entry in tuple(admitted.items()):
        source = entry["source"]
        recovery = source.get("recovery")
        if recovery is None:
            continue
        parent = admitted.get(recovery["parent_case_id"], {}).get("source", {})
        if parent.get("sha256") == recovery["parent_manifest_sha256"] and parent.get("recovery") is None:
            continue
        rejected.append({**source, "case_id": case_id, "reason": "missing_verified_recovery_parent"})
        (staging / entry["path"]).unlink()
        del admitted[case_id]


def _source_order(item, teacher_order):
    rank = len(teacher_order)
    if teacher_order and item.kind == "bundle":
        try:
            driver = read_object(item.source_file).get("driver")
            if driver in teacher_order:
                rank = teacher_order.index(driver)
        except (OSError, ValueError):
            pass
    return rank, item.kind != "export", item.label, item.path


def _validate_teacher_order(teacher_order):
    if (
        not isinstance(teacher_order, list | tuple)
        or any(not isinstance(name, str) or name not in TEACHER_DRIVERS for name in teacher_order)
        or len(teacher_order) != len(set(teacher_order))
    ):
        raise ValueError("teacher_order must contain unique supported teacher kinds")


def prepare_data(sources, output, *, train_cases, replay_bundle=None, teacher_order=(), student_replay=None):
    """Prepare indexed rows from collection exports or newly replayed train bundles.

    The replay callback receives (frozen case, original result with public history,
    source manifest) and must verify the selected config and replayed native outcome.
    """
    _validate_teacher_order(teacher_order)
    catalog = {}
    for case in train_cases:
        case_id = case.get("id")
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in catalog
            or case.get("partition", case.get("split")) != "train"
        ):
            raise ValueError("The frozen training catalog must contain unique train cases")
        catalog[case_id] = case
    if not catalog:
        raise ValueError("The training catalog is empty")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    candidates, empty_sources = {}, []
    for source in sorted({Path(source).absolute() for source in sources}):
        discovered = list(_candidates(source))
        if not discovered:
            empty_sources.append({"source": source.name, "reason": "no_source_episodes"})
        candidates.update({(item.kind, item.path): item for item in discovered})

    with TemporaryDirectory(prefix=".prepare-rigo-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        for directory in ("demonstrations", "images"):
            (staging / directory).mkdir(parents=True, exist_ok=True)
        admitted, rejected = {}, empty_sources
        for item in sorted(candidates.values(), key=lambda item: _source_order(item, teacher_order)):
            _admit_candidate(item, staging, catalog, admitted, rejected, replay_bundle, student_replay)
        _prune_recovery_orphans(staging, admitted, rejected)
        index = [admitted[case_id] for case_id in sorted(admitted)]
        artifacts = {}
        for entry in index:
            row = staging / entry["path"]
            artifacts[entry["path"]] = artifact_record(row)
            for relative in image_references(read_demonstration_row(row)["turns"]):
                if relative not in artifacts:
                    artifacts[relative] = artifact_record(staging / relative)
        for image in (staging / "images").iterdir():
            if image.relative_to(staging).as_posix() not in artifacts:
                image.unlink()
        manifest = {
            "version": DATASET_VERSION,
            "train_catalog_sha256": _digest([catalog[key] for key in sorted(catalog)]),
            "index": index,
            "artifacts": dict(sorted(artifacts.items())),
            "rejections": rejected,
            "counts": {
                "admitted": len(index),
                "rejected": len(rejected),
                "turns": sum(row["turns"] for row in index),
                "by_rejection": dict(sorted(Counter(row["reason"] for row in rejected).items())),
            },
        }
        if context_total := sum(row.get("context_turns", 0) for row in index):
            manifest["counts"]["context_turns"] = context_total
            manifest["counts"]["supervised_turns"] = manifest["counts"]["turns"] - context_total
        manifest["dataset_sha256"] = _digest(manifest)
        write_json(staging / DATASET_MANIFEST, manifest)
        staging.rename(output)
    return manifest
