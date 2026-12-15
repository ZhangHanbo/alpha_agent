"""Bind a teacher to an already verified and recorded simulator episode."""

from dataclasses import dataclass, replace
from time import monotonic
from typing import Any

from ..core.digest import fingerprint, is_sha256
from ..core.jsonio import write_new_json
from ..drivers.external import preflight_teacher_cli
from ..learn.teacher_evidence import (
    TEACHER_AUDIT,
    TEACHER_DRIVERS,
    TEACHER_EFFORT,
    TEACHER_LOG,
    TEACHER_MODEL,
    TEACHER_PROMPT,
    claude_requests,
    teacher_identity,
)
from .external import attached_client, finish_attached_episode


@dataclass(frozen=True)
class Teaching:
    result: dict
    identity: dict
    status: str


@dataclass(frozen=True)
class TeacherBinding:
    kind: str
    model: str | None = None
    harness: Any = None
    executable: str | None = None
    version: str | None = None

    @property
    def identity(self):
        if self.kind == "codex":
            return teacher_identity(self.version)
        if self.kind == "api":
            return {"driver": self.kind, "harness": self.harness.identity}
        if self.kind == "claude":
            return {"driver": self.kind, "model": self.model, "version": self.version}
        return {"driver": self.kind}

    def preflight(self):
        if self.kind in {"codex", "claude"}:
            executable, version = preflight_teacher_cli(self.kind)
            return replace(self, executable=executable, version=version)
        if self.harness is not None:
            self.harness.preflight()
        return self

    def drive(self, episode, timeout):
        if self.kind in {"codex", "claude"}:
            return self._drive_cli(episode, timeout)
        if self.kind == "api":
            outcome = self.harness.drive(episode, record_policy_view=True)
            prompts = [entry["prompt_sha256"] for entry in outcome["model_completions"]]
            if not prompts or not all(is_sha256(digest) for digest in prompts):
                raise ValueError("The API teacher did not record its model requests")
            if fingerprint(prompts) != outcome["prompt_sha256"]:
                raise ValueError("The API teacher prompt digest differs from its completed requests")
            return _finish_bound(
                episode,
                self.identity,
                outcome,
                prompt_sha256=outcome["prompt_sha256"],
                model_prompt_sha256=prompts,
            )
        return _drive_planner(episode, timeout)

    def _drive_cli(self, episode, timeout):
        options = {
            "record_policy_view": True,
            "model": self.model,
            "prompt": TEACHER_PROMPT,
            "timeout": timeout,
            "capture_content": False,
            "executable": self.executable,
        }
        if self.kind == "codex":
            options.update(model=TEACHER_MODEL, reasoning_effort=TEACHER_EFFORT)
        with attached_client(episode, self.kind, **options) as (client, bridge):
            if bridge.failure is not None:
                raise RuntimeError(f"The {self.kind} MCP bridge failed during collection") from bridge.failure
        result = finish_attached_episode(episode, client, bridge)
        version = client.get("client_version")
        if version != self.version:
            return Teaching(result, self.identity, "teacher_identity_changed")
        if self.kind == "codex":
            return Teaching(result, teacher_identity(version), client["status"])
        identity = {**self.identity, "version": version}
        if client["status"] != "completed":
            return Teaching(result, identity, client["status"])
        try:
            requests, explicit = claude_requests(episode.bundle.directory / TEACHER_LOG)
        except (OSError, AttributeError, TypeError, KeyError, ValueError):
            return Teaching(result, identity, "invalid_teacher_evidence")
        if not isinstance(version, str) or not version.strip() or not (explicit and bridge.explicit_finish):
            return Teaching(result, identity, "invalid_teacher_evidence")
        _write_audit(episode, identity, requests, explicit, prompt_sha256=fingerprint(TEACHER_PROMPT))
        return Teaching(result, identity, client["status"])


def resolve_teacher(config, *, local=None, api_model=None):
    """Read the selected binding without changing the default Codex configuration."""
    settings = config.get("teacher", {"kind": "codex"})
    if (
        not isinstance(settings, dict)
        or not isinstance(kind := settings.get("kind"), str)
        or kind not in TEACHER_DRIVERS
    ):
        raise ValueError("Teacher kind must be codex, claude, api, or pddlstream")
    allowed = {"kind", "order", "student_tools"}
    if kind == "claude":
        allowed.add("model")
    if settings.keys() - allowed:
        raise ValueError(f"Unexpected {kind} teacher settings: {sorted(settings.keys() - allowed)}")
    if kind == "claude":
        model = settings.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A Claude Code teacher requires an explicit model identifier")
        return TeacherBinding(kind, model=model)
    if kind == "api":
        from .harnesses import make_harness_run

        return TeacherBinding(kind, harness=make_harness_run(config, local=local, model=api_model, for_teacher=True))
    return TeacherBinding(kind)


def _write_audit(episode, identity, requests, explicit_finish, *, prompt_sha256, model_prompt_sha256=None):
    episode.bundle.update_provenance({"teacher": identity})
    target = episode.bundle.directory / TEACHER_AUDIT
    target.parent.mkdir(exist_ok=True)
    value = {
        "teacher": identity,
        "prompt_sha256": prompt_sha256,
        "executed_requests": requests,
        "explicit_finish": explicit_finish,
    }
    if model_prompt_sha256 is not None:
        value["model_prompt_sha256"] = model_prompt_sha256
    write_new_json(target, value)


def _finish_bound(episode, identity, outcome, *, prompt_sha256, model_prompt_sha256=None):
    explicit = outcome.get("explicit_finish") is True
    status = "client_failed" if outcome.get("error") else "completed" if explicit else "client_eof"
    _write_audit(
        episode,
        identity,
        outcome.get("executed_requests", []),
        explicit,
        prompt_sha256=prompt_sha256,
        model_prompt_sha256=model_prompt_sha256,
    )
    return Teaching(episode.finish(status, complete=status == "completed"), identity, status)


def _planner_step(bridge, ordinal, action):
    tool, args = action["tool"], action["args"]
    request_id = f"teacher-plan-{ordinal}"
    response = bridge.call(
        tool,
        {
            "request_id": request_id,
            "observation_id": bridge.session.observation["id"],
            "args": args,
            "intent": {"decision": "gather" if tool == "plan_task" else "execute"},
        },
    )
    return {"tool": tool, "request_id": request_id}, response


def _planned_actions(response, specs):
    receipt = response.structuredContent["receipt"]
    execution = receipt["execution"]
    evidence = execution["evidence"]
    actions = evidence.get("calls")
    if response.isError or execution["controls"] != 0 or not evidence.get("planner") or not isinstance(actions, list):
        raise ValueError("The native symbolic planner did not return a zero-control plan")
    for action in actions:
        if (
            not isinstance(action, dict)
            or action.keys() != {"tool", "args"}
            or not isinstance(action["tool"], str)
            or action["tool"] not in specs
            or action["tool"] in {"plan_task", "plan_motion"}
            or not isinstance(action["args"], dict)
        ):
            raise ValueError("The native symbolic plan contains an unavailable or malformed skill")
    if not actions:
        raise ValueError("The native symbolic planner returned an empty plan")
    return actions


def _drive_planner(episode, timeout):
    from ..interfaces.transports.mcp.bridge import RigoBridge

    session = episode.session
    lock = episode.adapter.identity.get("task_solver_lock")
    if "plan_task" not in session.specs or not isinstance(lock, dict) or not lock.get("commit"):
        raise ValueError("This simulator profile does not expose a verified PDDLStream plan_task")
    identity = {"driver": "pddlstream", "solver": lock}
    bridge = RigoBridge(session, record_policy_view=True)
    started = monotonic()
    first, response = _planner_step(bridge, 0, {"tool": "plan_task", "args": {}})
    requests = [first]
    error = None
    try:
        actions = _planned_actions(response, session.specs)
        for ordinal, action in enumerate(actions, 1):
            if session.finished:
                break
            if monotonic() - started >= timeout:
                raise ValueError("The episode reached its limit before executing the full symbolic plan")
            request, response = _planner_step(bridge, ordinal, action)
            requests.append(request)
            if response.isError and not session.finished:
                raise ValueError("A planned skill did not pass verified execution")
    except (AttributeError, KeyError, TypeError, ValueError) as failure:
        error = str(failure)
    if error is None:
        bridge.call("finish", {})
    return _finish_bound(
        episode,
        identity,
        {"explicit_finish": bridge.explicit_finish, "executed_requests": requests, "error": error},
        prompt_sha256=fingerprint(""),
    )
