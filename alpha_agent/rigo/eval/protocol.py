"""Freeze declared evaluation inputs and record observed reset provenance."""

from copy import deepcopy
from pathlib import Path
import re

from ..contracts import CONTRACT_VERSION
from ..contracts.open_task import is_open_tabletop, require_benchmark
from ..core.digest import is_sha256
from ..recording.artifacts import write_new_json
from ..runtime.tools.profiles import fingerprint
from .benchmarks import REVISIONS
from .catalog import COMPOSITION_TASKS, T08_TASKS, case_partition, validate_backend_options
from .faults import fault_schedule_digest


EVALUATION_PLAN_VERSION = "rigo.evaluation-plan/v1"
_PATH_FIELDS = {"runtime_python", "source_root", "config_root", "rpent_root", "asset_root", "checkpoint"}
_REVISION = re.compile(r"[a-f0-9]{40}")


def _portable(value):
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items() if key not in _PATH_FIELDS}
    return value


def backend_variant(config):
    """Name comparisons that use different AlphaGym environments or controllers."""
    validate_backend_options(config)
    backend = config["backend"]
    if backend != "alphagym":
        return backend
    if is_open_tabletop(config):
        return "alphagym_runtime_v2_open_tabletop"
    if env_id := config.get("simulator", {}).get("env_id"):
        return f"alphagym_env:{env_id}"
    task = config.get("simulator", {}).get("task")
    if task in COMPOSITION_TASKS:
        return "alphagym_runtime_v2_composition"
    if task in T08_TASKS:
        return "alphagym_runtime_v2_t08"
    return "alphagym_runtime_v2_relay" if task else "alphagym_legacy_relay"


def check_qualification(config, identity=None, *, qualification=False):
    """Require a declared and observed clean source revision for official qualification."""
    require_benchmark(config)
    if type(qualification) is not bool:
        raise ValueError("Qualification must be Boolean")
    variant = backend_variant(config)
    if not qualification:
        return
    simulator = config.get("simulator", {})
    # The legacy Relay and native adapters enforce their own built-in pins.
    needs_pin = variant.startswith(("alphagym_runtime_v2_", "alphagym_env:"))
    default = None if needs_pin else REVISIONS.get(config["backend"])
    revision = simulator.get("source_commit", default)
    if (
        simulator.get("allow_dirty")
        or simulator.get("allow_fallback_assets")
        or ((needs_pin or revision is not None) and not _valid_revision(revision))
    ):
        raise ValueError("Qualification requires a clean, explicitly pinned simulator source revision")
    if identity is not None:
        source = identity.get("robocasa", {}) if variant == "robocasa" else identity
        if (
            not _valid_revision(source.get("commit"))
            or revision is not None
            and source["commit"] != revision
            or any(item.get("dirty") or item.get("dirty_diff_sha256") for item in (source, identity))
            or identity.get("fallback_assets")
        ):
            raise ValueError("Observed simulator source does not match the clean qualification revision")


def _valid_revision(value):
    return isinstance(value, str) and _REVISION.fullmatch(value) is not None


def freeze_evaluation(output, config, cases, *, partition, client, policy_identity, qualification=False):
    """Publish case order and immutable evaluation identity before the first reset."""
    check_qualification(config, qualification=qualification)
    ordered = deepcopy(list(cases))
    case_ids = [case["id"] for case in ordered]
    if (
        not case_ids
        or len(case_ids) != len(set(case_ids))
        or any(case_partition(case) != partition for case in ordered)
    ):
        raise ValueError("Evaluation requires unique cases from the declared partition")
    inputs = {
        "contract": CONTRACT_VERSION,
        "backend": config["backend"],
        "backend_variant": backend_variant(config),
        "partition": partition,
        "ordered_cases": ordered,
        "qualification": qualification,
        "simulator": _portable(config.get("simulator", {})),
        "tools": _portable(config.get("tools", {})),
        "runtime": deepcopy(config.get("runtime", {})),
        "recording": deepcopy(config.get("recording", "video")),
        "fault_schedules": {case["id"]: fault_schedule_digest(case) for case in ordered},
    }
    result = {
        "version": EVALUATION_PLAN_VERSION,
        "inputs": inputs,
        "comparison_input_sha256": fingerprint(inputs),
        "client": client,
        "policy": deepcopy(policy_identity),
    }
    result["plan_sha256"] = fingerprint(result)
    write_new_json(Path(output) / "evaluation-plan.json", result)
    return result


def reset_provenance(identity):
    """Group aliases using native scene evidence independently of requested case and seed."""
    for key in ("reset_sha256", "scene_sha256", "initial_state_sha256", "observed_reset_sha256"):
        digest = identity.get(key)
        if is_sha256(digest):
            witness = {key: digest}
            if key == "initial_state_sha256" and identity.get("bddl_sha256"):
                witness["bddl_sha256"] = identity["bddl_sha256"]
            return {"realized_reset_sha256": fingerprint(witness), "realized_reset_evidence": key}
    return {"realized_reset_sha256": None, "realized_reset_evidence": None}


def episode_provenance(episode):
    """Augment a hosted episode's verified profile with its realized reset witness."""
    identity = getattr(episode.adapter, "case_identity", {}) or {}
    runtime = getattr(episode.adapter, "identity", {}) or {}
    return {
        **episode.session.provenance,
        **reset_provenance(identity),
        "runtime_identity_sha256": fingerprint(_portable(runtime)) if runtime else None,
    }


def _comparison_fields(manifest):
    """Select experiment controls, excluding model, driver, credentials and local paths."""
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    config = provenance.get("resolved_config")
    if not isinstance(config, dict):
        config = {}
    runtime = provenance.get("simulator")
    observed = provenance.get("runtime_identity_sha256")
    if observed is None and isinstance(runtime, dict) and runtime:
        observed = fingerprint(_portable(runtime))
    return {
        "complete": manifest.get("complete") is True or None,
        "case": manifest.get("case") or None,
        "backend": config.get("backend"),
        "simulator": _portable(config.get("simulator", {})),
        "runtime": config.get("runtime", {}) if config else None,
        "recording": config.get("recording", manifest.get("recording")),
        "step_mode": provenance.get("step_mode", False),
        "runtime_identity_sha256": observed,
        "realized_reset_sha256": provenance.get("realized_reset_sha256") or provenance.get("realized_scene_sha256"),
        **{
            key: provenance.get(key)
            for key in (
                "case_identity_sha256",
                "tool_profile_sha256",
                "embodiment_sha256",
                "reliability_sha256",
                "mode",
                "managed_ceiling",
            )
        },
    }


def compare_episode_identities(left, right):
    """Explain whether two sealed episode manifests describe the same experiment inputs."""
    a, b = _comparison_fields(left), _comparison_fields(right)
    missing = [
        key
        for key in a
        if any(value is None or key.endswith("_sha256") and not is_sha256(value) for value in (a[key], b[key]))
    ]
    differences = [key for key in a if key not in missing and a[key] != b[key]]
    return {"comparable": not (missing or differences), "differences": differences, "missing": missing}
