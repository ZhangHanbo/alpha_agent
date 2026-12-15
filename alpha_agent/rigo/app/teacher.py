"""Collect constrained teacher demonstrations that pass native replay."""

from contextlib import ExitStack
from math import isfinite
import sys

from ..contracts.open_task import require_benchmark
from ..core.jsonio import read_json, write_new_json
from ..eval.catalog import native_training_split
from ..learn.demonstrations import replay_recorded_call, replay_success, replay_turn_matches
from ..learn.prepare import read_teacher_parents
from ..learn.teacher_evidence import (
    GRASP_MISS,
    TEACHER_PROOF,
    build_bound_teacher_proof,
    build_teacher_proof,
    calls_fingerprint,
)
from ..recording import validate_bundle
from .episodes import hosted_episode, infrastructure_failure
from .evaluation import episode_provenance, evaluation_annex, summarize_evaluations
from .policy import session_policy
from .registry import open_backend
from .runs import RecordedRun
from .session import mobile_fault_backend, open_session
from .teacher_bindings import resolve_teacher


_LINEAGE_ONLY = frozenset({"id", "group", "condition", "faults", "parent_case_id"})


def _physical_case(case):
    return {key: value for key, value in case.items() if key not in _LINEAGE_ONLY}


def _parent_ids(config, cases, recovery_from):
    parent_ids = set()
    training_split = native_training_split(config)
    for case in cases:
        native = case.get("native_split", case.get("split"))
        if case.get("partition") != "train" or (training_split is not None and native != training_split):
            raise ValueError("Teacher demonstrations can only use native training cases")
        parent_id = case.get("parent_case_id")
        if parent_id is None and not case.get("faults"):
            continue
        if (
            not isinstance(parent_id, str)
            or not parent_id
            or parent_id == case["id"]
            or case.get("faults") != [GRASP_MISS]
            or not recovery_from
            or mobile_fault_backend(config) is None
        ):
            raise ValueError("A mobile recovery case needs its nominal parent and one frozen first-grasp miss")
        parent_ids.add(parent_id)
    if recovery_from and not parent_ids:
        raise ValueError("--recovery-from requires a selected recovery case")
    return parent_ids


def _validate_run(config, cases, timeout, max_admitted, recovery_from):
    require_benchmark(config)
    runtime, _ = session_policy(config)
    recording = config.get("recording", "turns")
    level = recording.get("level") if isinstance(recording, dict) else recording
    if (
        runtime.get("simulation") is False
        or runtime["mode"] != "bounded_auto"
        or runtime.get("allow_irreversible")
        or config.get("step_mode")
        or level == "off"
    ):
        raise ValueError("Teacher collection requires a bounded simulation profile with turn recording")
    if (
        type(timeout) not in {int, float}
        or not isfinite(timeout)
        or timeout <= 0
        or (max_admitted is not None and (type(max_admitted) is not int or max_admitted < 1))
    ):
        raise ValueError("Teacher timeout and admission cap must be positive")
    parent_ids = _parent_ids(config, cases, recovery_from)
    parents = read_teacher_parents(recovery_from, parent_ids) if parent_ids else {}
    for case in cases:
        if (parent_id := case.get("parent_case_id")) and _physical_case(case) != _physical_case(parents[parent_id][0]):
            raise ValueError(f"Recovery case {case['id']!r} changes its parent's native reset payload")
    return parents


def _restore_prefix(episode, parent):
    parent_case, result, provenance, manifest_sha256 = parent
    current = episode_provenance(episode)
    if not current["realized_reset_sha256"] or any(
        current[key] != provenance.get(key)
        for key in ("realized_reset_sha256", "runtime_identity_sha256", "tool_profile_sha256")
    ):
        raise ValueError("The recovery reset differs from its nominal parent")
    session = episode.session
    for expected in result["history"]:
        call = expected["call"]
        if call is None:
            break
        trigger = call["tool"] == "grasp" and expected["receipt"]["execution"]["controls"] > 0
        length = len(session.history)
        receipt = replay_recorded_call(session, expected)
        if len(session.history) != length + 1 or not replay_turn_matches(
            expected,
            session.history[-1],
            compare_outcome=not trigger,
        ):
            raise ValueError("The recovery prefix diverged from its nominal parent")
        if trigger:
            if expected["receipt"]["status"] != "ok" or receipt.get("reason") != "forced_grasp_miss":
                raise ValueError("The first executed parent grasp did not become a verified injected miss")
            return {
                "parent_case_id": parent_case["id"],
                "parent_manifest_sha256": manifest_sha256,
                "prefix_sha256": calls_fingerprint(session.history),
                "context_turns": len(session.history),
                "failed_grasp_request_id": call["request_id"],
            }
    raise ValueError("The parent trace has no executed grasp from which to branch")


def _verify_replay(config, case, original, provenance):
    with ExitStack() as stack:
        adapter = stack.enter_context(open_backend(config))
        if adapter.identity != provenance["simulator"]:
            return False
        session = open_session(stack, adapter, config, case)
        return all(provenance.get(key) == value for key, value in session.provenance.items()) and replay_success(
            session,
            original,
        )


def _collect_case(config, case, directory, timeout, parent, profiles, *, binding):
    with hosted_episode(config, case, directory, driver=binding.kind) as episode:
        provenance = episode_provenance(episode)
        profiles[case["id"]] = provenance
        episode.bundle.update_provenance(provenance)
        recovery = _restore_prefix(episode, parent) if parent is not None else None
        teaching = binding.drive(episode, timeout)
        result = teaching.result
        identity = episode.adapter.identity
        score = result["score"]
        if teaching.status != "completed":
            return result, teaching.status, identity
        if (
            not episode.complete
            or result["status"] != "completed"
            or score.get("success") is not True
            or score.get("scored") is False
        ):
            return result, "native_failure", identity
        try:
            if binding.kind == "codex":
                proof = build_teacher_proof(directory, case, result, teaching.identity.get("version"), recovery)
            else:
                proof = build_bound_teacher_proof(directory, case, result, teaching.identity, recovery)
        except (OSError, AttributeError, TypeError, KeyError, ValueError):
            return result, "invalid_teacher_evidence", identity
        if not _verify_replay(config, case, result, {**provenance, "simulator": identity}):
            return result, "native_replay_mismatch", identity
        write_new_json(directory / TEACHER_PROOF, proof)
    qualification = "qualified" if validate_bundle(directory)["valid"] else "invalid_bundle_checksum_or_format"
    return result, qualification, identity


def run_teacher_campaign(
    config,
    cases,
    output,
    *,
    timeout=900,
    max_admitted=None,
    recovery_from=None,
    argv=(),
    diagnose=None,
    local=None,
    api_model=None,
):
    """Attempt cases in frozen order, stopping at the explicit admission target."""
    config = {"recording": "turns", **config}
    parents = _validate_run(config, cases, timeout, max_admitted, recovery_from)
    binding = resolve_teacher(config, local=local, api_model=api_model).preflight()
    if binding.kind == "api":
        from .harnesses import harness_config

        config = harness_config(config)
    run = RecordedRun(
        output, config, cases, partition="train", client=f"{binding.kind}-teacher", policy_identity=binding.identity
    )
    annexes, attempts, profiles = [], [], {}
    qualified, identity = 0, {}
    with run.record(argv=argv):
        for index, case in enumerate(cases):
            directory = run.episode_path(index)
            try:
                parent = parents.get(case.get("parent_case_id"))
                result, qualification, identity = _collect_case(
                    config, case, directory, timeout, parent, profiles, binding=binding
                )
                annexes.append(evaluation_annex(result, qualification in {"qualified", "native_failure"}))
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                qualification = "infrastructure_error"
                annex_path = directory / "evaluator-annex.json"
                if annex_path.is_file():
                    annexes.append({**read_json(annex_path), "status": "infrastructure_error"})
                else:
                    annexes.append(infrastructure_failure(case, error)["evaluator_annex"])
                print(f"rigo: {case['id']}: {error}", file=sys.stderr)
                if diagnose is not None:
                    diagnose(error)
            attempts.append({"case_id": case["id"], "qualification": qualification})
            qualified += int(qualification == "qualified")
            if max_admitted is not None and qualified >= max_admitted:
                break
    run.write_protocol(identity, profiles)
    summary = {
        **summarize_evaluations(annexes),
        "demonstrations_verified": qualified,
        "teacher_attempts": attempts,
        "teacher_requested_admissions": max_admitted,
    }
    write_new_json(output / "summary.json", summary)
    return summary, int(qualified < (max_admitted if max_admitted is not None else 1))
