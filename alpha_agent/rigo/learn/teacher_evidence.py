"""Content-bind teacher episodes to executed calls and replay evidence."""

import json

from ..contracts import ToolCall
from ..core.digest import file_sha256, fingerprint, is_sha256
from ..core.jsonio import read_json
from ..drivers.external import DEFAULT_PROMPT, audit_tool_use
from ..recording.commands import safe_file


TEACHER_PROOF = "teacher-proof.json"
TEACHER_LOG = "agent/stdout.jsonl"
TEACHER_AUDIT = "agent/teacher-audit.json"
TEACHER_DRIVERS = frozenset({"codex", "claude", "api", "pddlstream"})
TEACHER_MODEL = "gpt-6.2-sol"
TEACHER_EFFORT = "medium"
PROOF_VERSION = "rigo.teacher-proof/v1"
BOUND_PROOF_VERSION = "rigo.teacher-proof/v2"
TEACHER_PROMPT = (
    DEFAULT_PROMPT + " Use request IDs starting with teacher- for new decisions. "
    "After receiving a failed action result, inspect current evidence and recover or choose another approach. "
    "For tool calls, use the declared intent fields, and leave free-text reasoning out of tool arguments."
)
GRASP_MISS = {"kind": "grasp_miss", "trigger": {"tool": "grasp", "nth": 1}, "params": {}}


def teacher_identity(version=None):
    return {"driver": "codex", "model": TEACHER_MODEL, "reasoning_effort": TEACHER_EFFORT, "version": version}


def _calls(history):
    return [row["call"] for row in history if row["call"] is not None]


def calls_fingerprint(history):
    return fingerprint([ToolCall.from_dict(call).to_dict() for call in _calls(history)])


def recovery_evidence(history, annex, recovery):
    """Verify that the frozen branch really encountered its named native miss."""
    count = recovery.get("context_turns")
    if type(count) is not int or not 0 < count < len(history):
        return False
    prefix = history[:count]
    trigger = prefix[-1]
    request = (trigger.get("call") or {}).get("request_id")
    fault_turns = [
        (turn["request_id"], fault) for turn in annex.get("turns", ()) for fault in turn.get("injected_faults", ())
    ]
    return (
        is_sha256(recovery.get("parent_manifest_sha256"))
        and all(row["call"] is not None for row in prefix)
        and recovery.get("prefix_sha256") == calls_fingerprint(prefix)
        and recovery.get("failed_grasp_request_id") == request
        and trigger["call"]["tool"] == "grasp"
        and trigger["receipt"].get("reason") == "forced_grasp_miss"
        and len(fault_turns) == 1
        and fault_turns[0][0] == request
        and all(fault_turns[0][1].get(key) == value for key, value in GRASP_MISS.items())
        and fault_turns[0][1].get("effect", {}).get("native_miss_injected") is True
    )


def _client_covers(log_path, history):
    pairs = []
    finished = False
    with log_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            item = event.get("item", {})
            if event["type"] != "item.completed" or item.get("type") != "mcp_tool_call":
                continue
            tool = item["tool"]
            finished |= tool == "finish" and item.get("status") == "completed"
            pairs.append((tool, item.get("arguments", {}).get("request_id")))
    ordered = iter(pairs)
    return (
        finished
        and any(row["receipt"].get("execution", {}).get("controls", 0) > 0 for row in history)
        and all(any((call["tool"], call["request_id"]) == pair for pair in ordered) for call in _calls(history))
    )


def claude_requests(log_path):
    """Read only approved Rigo requests and their correlated Claude tool replies."""
    if not audit_tool_use("claude", log_path)["rigo_only"]:
        raise ValueError("Claude used an undeclared tool")
    requested, replied = {}, {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["type"] not in {"assistant", "user"}:
            continue
        for block in event.get("message", {}).get("content", ()):
            if not isinstance(block, dict):
                continue
            if event["type"] == "assistant" and block.get("type") == "tool_use":
                item_id = block.get("id")
                name = block.get("name", "")
                if not isinstance(item_id, str) or not item_id or item_id in requested:
                    raise ValueError("Claude tool request IDs must be unique")
                requested[item_id] = {
                    "tool": name.removeprefix("mcp__rigo__"),
                    "request_id": block.get("input", {}).get("request_id"),
                }
            elif event["type"] == "user" and block.get("type") == "tool_result":
                item_id = block.get("tool_use_id")
                if item_id not in requested or item_id in replied:
                    raise ValueError("Claude tool result has no matching request")
                replied[item_id] = not block.get("is_error", False)
    if requested.keys() != replied.keys():
        raise ValueError("Claude tool requests lack terminal replies")
    finish = [item_id for item_id, row in requested.items() if row["tool"] == "finish"]
    boundary = bool(finish and finish == [next(reversed(requested))] and replied[finish[0]])
    requests = [row for row in requested.values() if row["tool"] not in {"observe", "describe_tool", "finish"}]
    return requests, boundary


def _check_recovery(case, result, recovery):
    if bool(case.get("parent_case_id")) != (recovery is not None) or (
        recovery is not None
        and (
            recovery.get("parent_case_id") != case["parent_case_id"]
            or not recovery_evidence(result["history"], result["evaluator_annex"], recovery)
        )
    ):
        raise ValueError("The recovery branch lacks matching native fault evidence")


def build_teacher_proof(directory, case, result, client_version, recovery=None):
    """Build evidence from the finalized client log and native action history."""
    history = result["history"]
    log_path = safe_file(directory, TEACHER_LOG)
    context_turns = recovery["context_turns"] if recovery else 0
    if (
        not isinstance(client_version, str)
        or not client_version.strip()
        or result.get("malformed_calls", 0)
        or not audit_tool_use("codex", log_path)["rigo_only"]
        or not _client_covers(log_path, history[context_turns:])
    ):
        raise ValueError("Codex events do not cover the executed teacher actions and explicit finish")
    _check_recovery(case, result, recovery)
    return {
        "version": PROOF_VERSION,
        "teacher": teacher_identity(client_version),
        "prompt_sha256": fingerprint(TEACHER_PROMPT),
        "case_sha256": fingerprint(case),
        "trace_calls_sha256": calls_fingerprint(history),
        "client_log_sha256": file_sha256(log_path),
        "native_replay_verified": True,
        "recovery": recovery,
    }


def _audited_requests(audit, teacher, history):
    if audit.get("explicit_finish") is not True:
        raise ValueError("The teacher did not explicitly finish its episode")
    if audit.get("teacher") != teacher or not is_sha256(audit.get("prompt_sha256")):
        raise ValueError("The teacher audit identity does not match the episode")
    if teacher["driver"] == "api":
        prompts = audit.get("model_prompt_sha256")
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(is_sha256(digest) for digest in prompts)
            or fingerprint(prompts) != audit["prompt_sha256"]
        ):
            raise ValueError("The API prompt digest does not cover its completed requests")
    expected = [{"tool": call["tool"], "request_id": call["request_id"]} for call in _calls(history)]
    if audit.get("executed_requests") != expected:
        raise ValueError("Teacher requests differ from the executed turn sequence")
    if not any(turn["receipt"]["execution"]["controls"] > 0 for turn in history):
        raise ValueError("A demonstration must perform native controls")


def _check_planner_trace(history, score):
    if not history or (history[0].get("call") or {}).get("tool") != "plan_task":
        raise ValueError("A model-based demonstration must start from a native plan")
    receipt = history[0]["receipt"]
    execution = receipt["execution"]
    evidence = execution["evidence"]
    skills = [{field: call[field] for field in ("tool", "args")} for call in _calls(history[1:])]
    plan = evidence.get("calls")
    if (
        receipt["status"] != "ok"
        or execution["controls"] != 0
        or not evidence.get("planner")
        or not isinstance(plan, list)
        or skills != plan[: len(skills)]
        or (len(skills) < len(plan) and not (score.get("terminated") is True and score.get("success") is True))
    ):
        raise ValueError("The native zero-control plan does not match its executed skills")


def build_bound_teacher_proof(directory, case, result, teacher, recovery=None):
    """Bind a non-Codex teacher's audited requests to the final native history."""
    audit_path = safe_file(directory, TEACHER_AUDIT)
    audit = read_json(audit_path)
    start = recovery["context_turns"] if recovery else 0
    if teacher.get("driver") not in TEACHER_DRIVERS - {"codex"} or result.get("malformed_calls", 0):
        raise ValueError("The teacher driver or its action history is invalid")
    _audited_requests(audit, teacher, result["history"][start:])
    _check_recovery(case, result, recovery)
    source_digest = None
    if teacher["driver"] == "claude":
        log = safe_file(directory, TEACHER_LOG)
        if claude_requests(log) != (audit["executed_requests"], True):
            raise ValueError("Claude's terminal tool replies do not match the episode")
        source_digest = file_sha256(log)
    elif teacher["driver"] == "pddlstream":
        _check_planner_trace(result["history"][start:], result["score"])
    return {
        "version": BOUND_PROOF_VERSION,
        "teacher": teacher,
        "prompt_sha256": audit["prompt_sha256"],
        "case_sha256": fingerprint(case),
        "trace_calls_sha256": calls_fingerprint(result["history"]),
        "client_log_sha256": source_digest,
        "audit_sha256": file_sha256(audit_path),
        "native_replay_verified": True,
        "recovery": recovery,
    }


def verify_teacher_proof(directory, manifest, case, result):
    """Reject ordinary external runs and detect altered client or recovery evidence."""
    proof = read_json(safe_file(directory, TEACHER_PROOF))
    provenance = manifest["provenance"]
    if isinstance(proof, dict) and proof.get("version") == BOUND_PROOF_VERSION:
        teacher = provenance.get("teacher", {})
        if (
            teacher.get("driver") != manifest.get("driver")
            or (
                teacher.get("driver") == "pddlstream"
                and teacher.get("solver") != provenance.get("simulator", {}).get("task_solver_lock")
            )
            or proof != build_bound_teacher_proof(directory, case, result, teacher, proof.get("recovery"))
        ):
            raise ValueError("The bound teacher proof does not match the episode")
        return proof
    teacher = provenance.get("external_client", {})
    if (
        not isinstance(proof, dict)
        or not isinstance(teacher, dict)
        or proof != build_teacher_proof(directory, case, result, teacher.get("version"), proof.get("recovery"))
        or proof["teacher"] != teacher
    ):
        raise ValueError("The Codex teacher proof does not match the episode")
    return proof
