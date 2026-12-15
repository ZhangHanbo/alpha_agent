"""Summarize recorded attempts. A task failure can have a complete evidence chain."""

from datetime import datetime
from pathlib import Path

from ..core.digest import fingerprint
from ..core.jsonio import read_json
from ..recording import read_events, read_trace, validate_bundle


def _sum(rows, *names):
    values = [next((row[name] for name in names if row.get(name) is not None), None) for row in rows]
    return sum(values) if values and all(isinstance(value, int | float) for value in values) else None


def _tool(turn):
    receipt = turn["receipt"]
    execution = receipt.get("execution") or {}
    evidence = execution.get("evidence") or {}
    risk = next((v["reason"] for v in receipt.get("verdicts", []) if v["layer"] == "risk"), None)
    return dict(
        name=turn["call"]["tool"],
        observation_id=turn["call"]["observation_id"],
        request_id=turn["call"]["request_id"],
        status=receipt["status"],
        reason=receipt.get("reason"),
        decision=turn["decision"],
        latency_s=turn["timing"].get("elapsed_s"),
        controls=execution.get("controls", 0),
        verification=receipt["verification"]["verdict"],
        interventions=len(execution.get("interventions", [])),
        policy={
            k: evidence.get(k)
            for k in ("inference_s", "prediction_controls", "executed_controls", "discarded_controls", "control_step")
        }
        | {"admission": risk}
        if turn["call"]["tool"] == "vla_act"
        else None,
    )


def episode_metrics(directory):
    directory = Path(directory)
    validation = validate_bundle(directory)
    if not validation["valid"] or not validation["complete"]:
        raise ValueError("Incomplete or damaged episode bundle " + str(validation["errors"]))
    manifest = read_json(directory / "manifest.json")
    result = read_json(directory / "result.json")
    method = read_json(directory / "method.json")
    provenance = manifest["provenance"]
    harness = provenance["harness"]
    identity = harness["model"]
    requests = method["model_completions"]
    usage = [row["usage"] for row in requests]
    turns = [_tool(t) for t in read_trace(directory) if t.get("call")]
    events = read_events(directory)
    started = datetime.fromisoformat(manifest["started"]).timestamp()
    elapsed = datetime.fromisoformat(manifest["ended"]).timestamp() - started
    duration = result["elapsed_s"]
    first = requests[0] if requests else {}
    first_s = None
    if first.get("started_s") and first.get("latency_s") is not None:
        first_s = first["started_s"] + first["latency_s"] - started
    score = result.get("score") or {}
    errors = []
    # A validated frozen program can execute without online model requests.
    frozen = harness.get("artifact_sha256") and method.get("program_runs")
    if (not requests and not frozen) or not all(r.get("model") and r.get("prompt_sha256") for r in requests):
        errors.append("missing_model_calls")
    if not turns or [t["request_id"] for t in turns] != [r["request_id"] for r in method["executed_requests"]]:
        errors.append("missing_receipts")
    if not score.get("scored", True) or type(score.get("success")) is not bool:
        errors.append("missing_native_score")
    if result["status"] != "completed" or not result.get("reason") or method.get("error"):
        errors.append("incomplete_attempt")
    config = provenance["resolved_config"]
    component_ids = {
        "model": identity,
        "harness": {k: harness[k] for k in ("kind", "binding", "settings", "artifact_sha256")},
        "tools": {"schema": provenance["tool_bindings_sha256"], "profile": provenance["tool_profile_sha256"]},
        "environment": provenance["simulator"],
        "protocol": {
            "runtime": config.get("runtime"),
            "recording": config.get("recording"),
            "contract": provenance["contract"],
            "ceiling": provenance["managed_ceiling"],
            "reliability": provenance["reliability_sha256"],
        },
    }
    return dict(
        episode_id=result["episode_id"],
        case=result["case_id"],
        complete=not errors,
        evidence_gaps=errors,
        components={name: fingerprint(value) for name, value in component_ids.items()},
        reset_sha256=provenance.get("realized_reset_sha256"),
        duration_s=elapsed,
        first_decision_s=first_s,
        initialization_s=provenance.get("initialization_s"),
        observation_reads=method.get("observation_reads"),
        termination=result["reason"],
        native_score=score,
        model=identity,
        model_calls=len(requests),
        model_latency_s=_sum(requests, "latency_s"),
        input_tokens=_sum(usage, "input_tokens", "prompt_tokens"),
        output_tokens=_sum(usage, "output_tokens", "completion_tokens"),
        cost_usd=_sum(usage, "cost_usd"),
        gpu_s=_sum(usage, "gpu_s"),
        decision_turns=method.get("turns", len(requests)),
        invalid_calls=result.get("malformed_calls", 0) + sum(t["status"] == "rejected" for t in turns),
        recoveries=sum(t["decision"] == "recover" for t in turns),
        rsi=method.get("rsi"),
        controls=result["controls"],
        controls_per_elapsed_s=result["controls"] / duration if duration else None,
        tool_calls=turns,
        interventions=sum(t["interventions"] for t in turns),
        operator_interventions=sum(e["kind"] == "operator.takeover" for e in events),
        timeouts=sum("timeout" in str(t["reason"]) for t in turns),
        disconnects=sum("disconnect" in str(t["reason"]) for t in turns),
        duplicate_requests=len(turns) - len({t["request_id"] for t in turns}),
    )


def _verify_group(directory, key, cell, value):
    from .matrix import QWEN_REVISION
    from ..runtime.tools.bindings import canonical_profile

    manifest = read_json(directory / "manifest.json")
    resolved = manifest["provenance"]["resolved_config"]
    # Matrix plans pin both fields. Verify archived plans without importing a retired adapter.
    archived = cell["config"]
    if resolved != {**archived, "tools": canonical_profile(archived["tools"])}:
        raise ValueError("Actual configuration differs from the frozen plan")
    expected_harnesses = {"capx"} if key == "B" else {"cap", "agentic_libero"}
    if (
        resolved["harness"]["kind"] not in expected_harnesses
        or resolved["harness"].get("settings", {}).get("rsi", {}).get("max_revisions_per_episode", 0) != 0
        or resolved["simulator"].get("env_id") not in {"dual_franka", "playground.franka"}
        or resolved["simulator"].get("env_task") != "block_transfer"
        or resolved["recording"] != "turns"
    ):
        raise ValueError("Not a frozen Franka matrix episode")
    model = value["model"]
    transport = model.get("transport", "commercial_api")
    if key == "C":
        if (
            model.get("revision") != QWEN_REVISION
            or model.get("returned_model") != "Qwen/Qwen3.5-4B"
            or model.get("model") != "Qwen/Qwen3.5-4B"
            or transport != "vllm"
        ):
            raise ValueError("Unverified Qwen identity")
    elif transport not in ("commercial_api", "codex_cli") or not model.get("revision"):
        raise ValueError("Unpinned or unexpected commercial model")
    tools = {"focus_view", "project_target", "ee_move", "gripper_set"}
    if key == "D":
        tools.add("plan_motion")
    if set(resolved["tools"]["include"]) != tools:
        raise ValueError("Unexpected resolved arm tools")


def paired_report(directories):
    """Accept multiple independently scheduled groups only when both reset witnesses match."""
    from .matrix import CASES, VARIATIONS

    rows, gaps, seen = {}, [], set()
    for root in directories:
        root = Path(root)
        plan = read_json(root / "plan.json")
        for key in VARIATIONS:
            if not (root / key).is_dir():
                continue
            if key in rows:
                raise ValueError(f"Ambiguous evidence for group {key}")
            rows[key] = []
            for i, case in enumerate(CASES):
                directory = root / key / "episodes" / f"{i:05d}"
                try:
                    value = episode_metrics(directory)
                    if value["case"] != case or not value["reset_sha256"] or value["episode_id"] in seen:
                        raise ValueError("Missing reset, duplicate episode or incorrect case")
                    seen.add(value["episode_id"])
                    _verify_group(directory, key, plan["cells"][key], value)
                    if not value["complete"]:
                        gaps.append([key, case, value["evidence_gaps"]])
                    rows[key].append({**value, "path": str(directory)})
                except (ValueError, KeyError, TypeError, OSError) as error:
                    gaps.append([key, case, str(error)])
    for key, group in rows.items():
        if len(group) == 2 and group[0]["components"] != group[1]["components"]:
            gaps.append([key, "identity_drift"])
        if key == "A" or not rows.get("A"):
            continue
        for baseline, other in zip(rows["A"], group, strict=False):
            observed = {k for k, v in baseline["components"].items() if other["components"][k] != v}
            if observed != {VARIATIONS[key]} or baseline["reset_sha256"] != other["reset_sha256"]:
                gaps.append([key, other["case"], "unmatched_reset_or_components", sorted(observed)])
    missing = sorted(VARIATIONS.keys() - rows.keys())
    return dict(
        schema="rigo.paired-development/v1",
        groups=rows,
        evidence_gaps=gaps,
        missing_groups=missing,
        verified=not gaps and not missing,
        recorded=sum(map(len, rows.values())),
    )
