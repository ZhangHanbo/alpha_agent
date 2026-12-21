"""Rigo v2 execution. A new trial replaces the worker, never the episode's budget."""

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict
from difflib import unified_diff
from time import monotonic
from uuid import uuid4

from ..core.digest import fingerprint
from .metrics import MeteredModel, Recoveries, _total
from .protocol import Halt, Limits, Simulator, code, harness_spec, public


class EpisodePort:
    """Public capability passed to a trusted harness. No reset, judge or recorder access."""

    simulation = True

    def __init__(self, host):
        self.__host = host

    @property
    def finished(self):
        return self.__host.finished

    @property
    def remaining_budget(self):
        return self.__host.budget()

    def observe(self):
        return self.__host.observe()

    def call(self, tool, args, *, observation_id, request_id=None, **kwargs):
        host = self.__host
        payload = ("tool", tool, args, observation_id, kwargs)
        return host.once(request_id, payload, lambda key: host.call(key, tool, args, observation_id, kwargs))

    def run_policy(self, artifact, *, mode="continue", request_id=None):
        host = self.__host
        return host.once(
            request_id, ("policy", artifact, mode), lambda key: host.run_policy(key, deepcopy(artifact), mode)
        )

    def finish(self):
        self.__host.done = True
        return {"episode_finished": True}

    def debugging(self, *, since=None):
        return self.__host.debugging(since)

    def recovery(self, *, cause, goal):
        return self.__host.recovery.mark(cause, goal)


def _rejected(reason):
    return {"started": False, "program_ok": False, "error": str(reason)}


def _diff(old, new):
    return "\n".join(unified_diff(old.splitlines(), new.splitlines(), "previous", "current", lineterm=""))


class Episode:
    _initial_code = staticmethod(code)

    def __init__(self, config, case, limit, backend_factory, tools, artifact, emit, cancelled):
        self.started = monotonic()
        self.limits = Limits.resolve(config, limit, case)
        self.single_look = config.get("protocol") == "native"
        self.emit = emit
        self.cancelled = cancelled or (lambda: False)
        self.backend_factory = backend_factory
        self.backend: Simulator | None = None
        self.tools = tools.for_trial() if hasattr(tools, "for_trial") else tools
        preparation = config.get("task_preparation") or {}
        provenance = preparation.get("provenance") or {}
        self.preparation_resets = frozenset(preparation.get("reset_digests") or provenance.get("reset_digests") or ())
        self.initial = deepcopy(artifact)
        self.active_source, self.active_digest = self._initial_code(self.initial) if self.initial else ("", None)
        self.spec = {}
        self.read_tools = {"observe", "observation.capture", "focus_view"}
        for desc in [*getattr(tools, "specs", ()), *getattr(tools, "descriptors", {}).values()]:
            if isinstance(desc, dict) and desc.get("effect") in {"read", "none"}:
                self.read_tools.add(desc["name"])
        self.done = False
        self.direct_action = False
        self.in_program = False
        self.debugging_now = False
        self.previous_controls = 0
        self.requests = {}
        self.port = EpisodePort(self)
        self.recovery = Recoveries(self)
        self.trial = {}
        self.model = None
        identity = uuid4().hex
        self.row = {
            "id": identity,
            "episode_id": identity,
            "experiment_id": config.get("id"),
            "case": deepcopy(case),
            "episode_role": config.get("episode_role", "scoring"),
            "seed": case.get("seed"),
            "revision_limit": limit,
            "limits": asdict(self.limits),
            "status": "running",
            "termination_reason": None,
            "task_success": None,
            "program_ok": None,
            "protocol_success": None,
            "reset_digest": None,
            "model_digest": None,
            "revisions": 0,
            "calls": 0,
            "controls": 0,
            "debug_s": 0.0,
            "reset_s": 0.0,
            "online_s": 0.0,
            "execution_s": 0.0,
            "recovery_s": None,
            "initial_generation_s": None,
            "trials": [],
            "revision_history": [],
            "recoveries": [],
            "outcome": {},
            "artifact_digest": fingerprint(artifact) if artifact else None,
            "tool_digest": getattr(tools, "digest", None),
            "model": config.get("model"),
            "autonomous": True,
        }

    @property
    def step(self):
        return self.backend.controls if self.backend is not None else self.trial.get("controls", 0)

    @property
    def controls(self):
        return self.previous_controls + self.step

    def budget(self):
        return {
            "controls": max(0, self.limits.max_controls - self.controls),
            "wall_s": max(0, self.limits.max_wall_s - (monotonic() - self.started)),
            "calls": max(0, self.limits.max_calls - self.row["calls"]),
            "revisions": max(0, self.limits.max_revisions_per_episode - self.row["revisions"]),
        }

    def _boundary(self):
        if self.cancelled():
            return "cancelled"
        left = self.budget()
        for key in ("wall_s", "controls", "calls"):
            if left[key] <= 0:
                return f"{key}_budget"
        return "policy_stop" if self.done else None

    @property
    def finished(self):
        return bool(self._boundary() or getattr(self.backend, "finished", False))

    def check(self):
        if reason := self._boundary():
            raise Halt(reason)
        if self.backend is not None:
            self.backend.remaining_budget = self.budget()

    def event(self, kind, data):
        if self.emit is None:
            return
        ids = {
            key: self.row[key]
            for key in ("episode_id", "experiment_id", "episode_role", "seed", "revisions", "revision_limit")
        }
        record = {**ids, "trial_id": self.trial.get("id"), "step": self.step, "elapsed_s": monotonic() - self.started}
        self.emit(kind, deepcopy({**record, **data}))

    def once(self, request_id, payload, dispatch):
        key = request_id if request_id is not None else uuid4().hex
        if not isinstance(key, str) or not key:
            raise ValueError("An explicit request_id must be a nonempty string")
        digest = fingerprint(payload)
        if key in self.requests:
            previous, result = self.requests[key]
            if previous != digest or result is None:
                raise ValueError("Conflicting or unfinished episode request")
            return deepcopy(result)
        # Reserve before dispatch. A lost reply must never replay an uncertain motion.
        self.requests[key] = (digest, None)
        result = dispatch(key)
        self.requests[key] = (digest, deepcopy(result))
        return result

    @contextmanager
    def debugging(self, since=None):
        if self.debugging_now:
            yield
            return
        self.debugging_now = True
        start = max(self.started, since) if since is not None else monotonic()
        excluded = self.row["execution_s"]
        try:
            yield
        finally:
            self.debugging_now = False
            spent = monotonic() - start - (self.row["execution_s"] - excluded)
            self.row["debug_s"] += max(0.0, spent)

    def new_trial(self):
        self.check()
        if self.backend is not None:
            self.close_trial()
            self.previous_controls += self.trial["controls"]
            self.direct_action = False
        self.trial = trial = {
            "id": uuid4().hex,
            "programs": [],
            "tools": [],
            "controls": 0,
            "reset_digest": None,
            "reset_s": None,
            "ready": False,
        }
        self.row["trials"].append(trial)
        self.recovery.pending.clear()
        self.event("trial.started", {"trial": trial})
        started = monotonic()
        self.backend = backend = self.backend_factory(deepcopy(self.row["case"]))
        if begin := getattr(backend, "begin_episode", None):
            begin(self.row["id"], trial["id"])
        if bind := getattr(backend, "bind_port", None):
            bind(self.port)
        self.check()
        try:
            backend.reset(deepcopy(self.row["case"]))
        except Exception as error:
            trial["reset_error"] = str(error)
            raise
        finally:
            trial["reset_s"] = monotonic() - started
            self.row["reset_s"] += trial["reset_s"]
        trial["reset_digest"] = backend.reset_digest
        if len(self.row["trials"]) == 1:
            self.row["reset_digest"] = backend.reset_digest
            self.row["control_contract"] = getattr(backend, "control_contract", None)
        elif not backend.reset_digest or backend.reset_digest != self.row["reset_digest"]:
            raise ValueError("A restart produced a different or unverifiable initial scene")
        elif getattr(backend, "control_contract", None) != self.row["control_contract"]:
            raise ValueError("A restart changed the control contract")
        # Different seeds can alias a saved initialization. Never expose it to the
        # scoring harness or native judge once it has been used in task search.
        if self.row["episode_role"] == "scoring" and self.preparation_resets:
            if not backend.reset_digest or backend.reset_digest in self.preparation_resets:
                trial["reset_error"] = "Scoring requires a distinct realized reset from target-task preparation"
                raise ValueError(trial["reset_error"])
        trial["ready"] = True
        self.event("trial.ready", {"reset_digest": backend.reset_digest})
        self.check()

    def close_trial(self):
        backend = self.backend
        if backend is None:
            return
        self.trial["controls"] = self.step
        self.backend = None
        try:
            result = backend.close()
            if isinstance(result, dict):
                self.trial.setdefault("videos", []).extend(result.get("videos", []))
        except Exception as error:
            self.trial["close_error"] = str(error)
            # A failed reset may already have reaped its worker. Preserve its root cause.
            if self.trial["ready"]:
                raise
        finally:
            self.event("trial.completed", {"trial": self.trial})

    def _worker(self) -> Simulator:
        if self.backend is None:
            raise RuntimeError("No active simulation trial")
        return self.backend

    def observe(self):
        self.check()
        view = public(self._worker().observe())
        causes = [
            {key: record[key] for key in ("request_id", "name", "status", "reason", "verification")}
            for record in list(self.recovery.pending.values())[-8:]
        ]
        if hasattr(self.tools, "dispatch"):
            view["tools"] = self.tools.specs
        return {**view, "budgets": self.budget(), "episode_finished": self.finished, "recovery_causes": causes}

    def call(self, key, name, args, observation_id, kwargs):
        self.check()
        if self.finished:
            raise Halt("trial_terminal")
        before = self.step
        started = monotonic()
        self.row["calls"] += 1
        if not self.in_program and name not in self.read_tools:
            self.direct_action = True
        dispatch = getattr(self.tools, "dispatch", None)
        if dispatch:
            raw = dispatch(self._worker(), name, deepcopy(args), observation_id, self.budget(), kwargs)
        else:
            raw = self._worker().call(name, deepcopy(args), observation_id=observation_id, **kwargs)
        self.trial.setdefault("videos", []).extend(raw.get("receipt", raw).get("videos", []))
        reply = public(raw)
        receipt = dict(reply.get("receipt", reply))
        receipt["request_id"] = key
        verdict = receipt.get("verification") or {}
        entry = {
            "trial_id": self.trial["id"],
            "program_digest": self.active_digest,
            "request_id": key,
            "name": name,
            "status": receipt.get("status", "unknown"),
            "reason": receipt.get("reason"),
            "verification": verdict.get("verdict", "inconclusive"),
            "effect_id": verdict.get("effect_id") or fingerprint(args),
            "read_only": name in self.read_tools,
            "start_step": before,
            "step": self.step,
            "elapsed_s": monotonic() - started,
        }
        if dispatch:
            entry["receipt"] = public(receipt)
        self._annotate_tool(entry, receipt)
        self.trial["tools"].append(entry)
        self.event("tool.completed", entry)
        self.recovery.observe(entry, started)
        body = reply if "receipt" in reply else self._worker().observe()
        if dispatch:
            body = {**body, "tools": self.tools.specs}
        return {**public(body), "receipt": receipt, "budgets": self.budget(), "episode_finished": self.finished}

    def _annotate_tool(self, entry, receipt):
        """The continuous trial runtime attaches the host's effect contract here."""

    def _host_skill(self, artifact):
        return "skill_program" in artifact

    def _validate(self, artifact):
        if self._host_skill(artifact):
            steps = artifact["skill_program"]
            if not isinstance(steps, list) or not steps or len(steps) > self.budget()["calls"]:
                raise ValueError("Invalid sequence or insufficient tool budget")
            for step in steps:
                if (
                    not isinstance(step, dict)
                    or set(step) != {"tool", "args"}
                    or not isinstance(step["tool"], str)
                    or not isinstance(step["args"], dict)
                ):
                    raise ValueError("Invalid executable tool sequence")
            # CAP checks literal fields and the direction of references at preflight.
            # Dynamic values are validated against the tool schema at dispatch.
            if getattr(self.tools, "program_format", None) != "cap":
                for step in steps:
                    self.tools.resolve(step["tool"], step["args"])
                return
        errors = self._worker().preflight(artifact)
        if errors:
            raise ValueError(str(errors))

    def _skill(self, artifact, on_start, request_id):
        receipts = []
        resolve_step = getattr(self.tools, "resolve_step", None)

        def result(error=None, failed_step=None):
            return {
                "program_ok": error is None,
                "receipts": receipts,
                "last_receipt": receipts[-1] if receipts else None,
                "steps_executed": len(receipts),
                "tool_calls": len(receipts),
                "error": error,
                **({"failed_step": failed_step} if error is not None else {}),
            }

        for index, step in enumerate(artifact["skill_program"]):
            if self.finished:
                return result("episode_finished", index)
            name, args = step["tool"], step["args"]
            if resolve_step:
                try:
                    name, args = resolve_step(step, receipts)
                except (ValueError, LookupError) as error:
                    return result(str(error), index)
            view = self.observe()
            child_id = fingerprint({"policy": request_id, "trial": self.trial["id"], "step": index})
            if index == 0:
                on_start()
            reply = self.port.call(name, args, observation_id=view["observation"]["id"], request_id=child_id)
            receipt = reply["receipt"]
            receipts.append(receipt)
            if not self._step_completed(name, receipt):
                return result("unverified_skill_step", index)
        return result()

    def _step_completed(self, name, receipt):
        return receipt.get("status") == "ok" and (receipt.get("verification") or {}).get("verdict") == "met"

    def _admit(self, artifact, mode, changed):
        if mode not in {"continue", "restart"} or self.in_program:
            raise ValueError("Invalid or nested execution")
        if self.recovery.explicit is not None and (mode == "restart" or changed or self.active_digest is None):
            raise ValueError("Recovery must preserve the program and scene")
        if changed and not self.spec.get("supports_debugging"):
            raise ValueError("This harness requires a frozen program")
        if changed and not self.budget()["revisions"]:
            raise ValueError("revision_budget_exhausted")
        if mode == "restart" and self.single_look:
            raise ValueError("Native one-look protocols cannot restart a trial")
        if mode == "restart" and (not changed or not self.trial["programs"] and not self.direct_action):
            raise ValueError("A restart requires a changed program after an execution")
        if mode == "continue" and self.finished:
            raise ValueError("A terminal scene cannot continue")
        self._validate(artifact)

    def _program_switch(self):
        # A committed switch ends v2 recovery lineage, a rejected draft does not.
        self.recovery.pending.clear()

    def run_policy(self, key, artifact, mode):
        self.check()
        try:
            text, digest = code(artifact)
            changed = bool(self.active_digest or self.direct_action) and self.active_digest != digest
            with self.debugging() if changed else nullcontext():
                self._admit(artifact, mode, changed)
        except (ValueError, SyntaxError, LookupError, TypeError) as error:
            self.event("policy.rejected", {"reason": str(error), "request_id": key})
            return _rejected(error)
        if mode == "restart":
            with self.debugging():
                self.new_trial()
        self.check()
        record = {
            "request_id": key,
            "source": text,
            "digest": digest,
            "mode": mode,
            "trial_id": self.trial["id"],
            "diff": _diff(self.active_source, text) if changed else "",
            "start_step": self.step,
            "started": False,
            "program_ok": False,
        }
        execution_start = None

        def start():
            nonlocal execution_start
            if execution_start is not None:
                raise RuntimeError("Duplicate policy launch")
            self.check()
            execution_start = monotonic()
            if self.active_digest != digest:
                self._program_switch()
            self.active_digest, self.active_source = digest, text
            record["started"] = True
            if changed:
                self.row["revisions"] += 1
                record["number"] = self.row["revisions"]
                self.row["revision_history"].append(record)
            self.trial["programs"].append(record)
            self.event("policy.started", record)

        try:
            self.in_program = True
            hosted_skill = self._host_skill(artifact)
            outcome = (
                self._skill(artifact, start, key)
                if hosted_skill
                else self._worker().run_policy(artifact, on_start=start)
            )
            if execution_start is None:
                if mode == "restart":
                    self.done = True
                    raise RuntimeError("Restarted trial failed to launch its admitted revision")
                return _rejected(outcome.get("error", "The backend declined to launch the policy"))
            return self._record_outcome(outcome, record, hosted_skill)
        finally:
            self.in_program = False
            if execution_start is not None:
                record.update(step=self.step, elapsed_s=monotonic() - execution_start)
                self.row["execution_s"] += record["elapsed_s"]
                self.event("policy.completed", record)

    def _record_outcome(self, outcome, record, hosted_skill):
        # Hosted children are charged once by Episode.call, including failed steps.
        if not hosted_skill:
            count = outcome.get("tool_calls", 0)
            if type(count) is not int or count < 0:
                raise ValueError("Backend tool_calls must be a nonnegative integer")
            self.row["calls"] += count
        for field in ("program_ok", "protocol_success"):
            if field in outcome:
                self.row[field] = outcome[field]
        fields = ("program_ok", "error", "videos", "protocol_success", "tool_calls")
        if hosted_skill:
            fields += ("steps_executed", "failed_step", "receipts", "last_receipt")
        for field in fields:
            if field in outcome:
                record[field] = outcome[field]
        return {**public(outcome), "started": True}

    def _run_harness(self, harness):
        return harness.run_episode

    def _make_model(self, model):
        return MeteredModel(model, self)

    def drive(self, config, harness_factory, model_factory, experience):
        self.event("episode.started", self.row)
        harness = harness_factory()
        self.spec = self.row["harness"] = harness_spec(harness)
        model = model_factory()
        self.model = self._make_model(model)
        identity = getattr(self.model, "identity", None)
        if isinstance(identity, Mapping) and any(
            isinstance(identity.get(k), str) and identity[k].strip()
            for k in ("model", "name", "id", "model_id", "fingerprint", "digest")
        ):
            serialize = getattr(identity, "to_dict", None)
            self.row["model_digest"] = fingerprint(serialize() if callable(serialize) else dict(identity))
        elif model is None and (self.initial or not self.spec.get("requires_model", True)):
            # A frozen execution can explicitly have no inference dependency.
            self.row["model_digest"] = fingerprint({"inference": "disabled"})
        self.new_trial()
        result = self._run_harness(harness)(
            self.port,
            self.model if model is not None else None,
            self.tools,
            artifact=self.initial,
            experience=deepcopy(experience),
            settings=deepcopy(config.get("settings", {})),
        )
        if not isinstance(result, dict):
            raise ValueError("run_episode must return a mapping")
        outcome = dict(result)
        if "experience_update" in outcome:
            try:
                fingerprint(outcome["experience_update"])
            except (TypeError, ValueError, RecursionError):
                outcome.pop("experience_update")
                outcome["experience_error"] = "Invalid non-JSON experience update"
        self.row["outcome"] = public(outcome)
        if self.row["program_ok"] is None and result.get("program_ok") is False:
            self.row["program_ok"] = False
        boundary = self._boundary()
        if boundary and boundary != "policy_stop":
            reason = boundary
        elif getattr(self.backend, "finished", False):
            reason = "trial_terminal"
        else:
            reason = result.get("stop_reason") or "policy_stop"
        self.row["termination_reason"] = reason

    def finalize(self):
        row = self.row
        stopped = monotonic()
        row["online_s"] = stopped - self.started
        try:
            if self.backend is not None and self.trial["ready"]:
                score = self.backend.score()
                native = score.get("task_success", score.get("success"))
                if type(native) is bool and score.get("scored", True) is not False:
                    row["task_success"] = native
                row["native_score"] = score
                if type(score.get("operator_goal_success")) is bool:
                    row["operator_goal_success"] = score["operator_goal_success"]
        finally:
            try:
                self.close_trial()
            finally:
                row["finalize_s"] = monotonic() - stopped
                self._record_metrics()

    def _record_metrics(self):
        row = self.row
        row["controls"] = self.controls
        if self.model:
            row.update(self.model.metrics())
        if not self.spec.get("revisions_verifiable", True):
            row["revisions"] = None
        if self.spec.get("supports_recovery"):
            row["recovery_s"] = _total(row["recoveries"], "elapsed_s")
        else:
            row["recoveries"] = None
        row["tool_s"] = sum(t["elapsed_s"] for trial in row["trials"] for t in trial["tools"])
        if self.model and self.model.requests and not self.initial and not self.model.requests[0]["debugging"]:
            row["initial_generation_s"] = self.model.requests[0]["elapsed_s"]
        row["generation_s"] = row["initial_generation_s"]
