"""Task-local scheduling, resource charging and isolation between trials."""

from copy import deepcopy
from time import monotonic
from threading import Lock

from ...core.digest import fingerprint
from ..metrics import _total
from ..experiment import _update
from ..protocol import Halt, harness_spec, public
from .reports import history_for, success, summarize
from .trial import TaskMeter, run_trial


class DebugPort:
    def __init__(self, task):
        self.__task = task
        self.__lease = Lock()

    @property
    def remaining(self):
        return self.__task.remaining

    @property
    def initializations(self):
        return len(self.__task.task["debug_cases"])

    def apply_experience(self, trial_id):
        if not self.__lease.acquire(blocking=False):
            raise ValueError("A debug trial is active")
        try:
            return self.__task.apply_experience(trial_id)
        finally:
            self.__lease.release()

    def run_debug_trial(self, execute_candidate, *, initialization="next", verify=False, request_id=None):
        if not callable(execute_candidate) or type(verify) is not bool:
            raise ValueError("A debug trial needs an execution callback and a boolean verification flag")
        if not self.__lease.acquire(blocking=False):
            raise ValueError("A debug trial is already active")
        try:
            return self.__task.debug_trial(execute_candidate, initialization, verify, request_id)
        finally:
            self.__lease.release()


class _Candidate:
    def __init__(self, harness, callback):
        self.harness = harness
        self.callback = callback

    def describe(self):
        return self.harness.describe()

    def run_trial(self, trial, *args, **kwargs):
        return self.callback(trial)


class _SearchModel:
    """Charge calls inside callbacks to their trial, compilation between callbacks to the task."""

    def __init__(self, task):
        self.task = task
        self.base = task.model()
        self.overhead = TaskMeter(self.base, task, task)
        self.identity = getattr(self.base, "identity", None)

    def preflight(self):
        return self.overhead.preflight()

    def complete(self, *args, **kwargs):
        meter = self.task.running.model if self.task.running else self.overhead
        return meter.complete(*args, **kwargs)


class TaskRun:
    debugging_now = True

    def __init__(self, plan, task, budget, binding, snapshot, emit, cancelled, started):
        self.plan = plan
        self.task = task
        self.budget = budget
        self.binding = binding
        self.snapshot = deepcopy(snapshot)
        self.artifact = deepcopy(binding.get("artifact"))
        self.emit = emit
        self.cancelled = cancelled
        self.limits = plan["limits"]
        self.history, self.history_status = history_for(binding, budget)
        self.started = started
        self.model_calls = 0
        self.controls = 0
        self.running = None
        self.search = None
        self.requests = {}
        self.trials = []
        self.debug_active = False
        self.next_index = 0
        self.blocked = None
        self.context = {
            "experiment_id": plan["id"],
            "task_id": task["id"],
            "task": task["task"],
            "environment": task["environment"],
            "budget": budget,
            "num_test_trials": len(task["test_cases"]),
        }
        self.record = {
            **self.context,
            "id": task["id"],
            "base_id": task["base_id"],
            "history_status": self.history_status,
            "artifact": task.get("artifact"),
            "experience_digest": fingerprint(self.snapshot),
            "experience_updates": [],
        }
        self.settings = deepcopy(binding.get("settings", plan["harness"]["settings"]))
        self.extra_s = 0.0
        self.extra_usd = 0.0
        self.extra_calls = 0

    @property
    def remaining(self):
        return max(0, self.budget - len(self.history) - len(self.trials))

    def event(self, kind, data):
        self.emit(kind, deepcopy({**self.context, **data}))

    def check(self):
        if self.cancelled():
            raise Halt("cancelled")
        if self.blocked:
            raise Halt(self.blocked)
        if (
            self.limits.get("max_task_wall_s") is not None
            and monotonic() - self.started >= self.limits["max_task_wall_s"]
        ):
            raise Halt("task_wall_s_budget")

    def model(self):
        return self.binding["model_factory"]()

    def _resolve(self, initialization):
        pool = self.task["debug_cases"]
        if not pool:
            raise ValueError("No authorized debug layout")
        if initialization == "repeat":
            if not self.trials:
                raise ValueError("No previous layout to repeat")
            return self.trials[-1]["initialization"], self.trials[-1].get("reset_digest")
        if initialization == "next":
            initialization = self.next_index % len(pool)
            self.next_index += 1
        if type(initialization) is not int or not 0 <= initialization < len(pool):
            raise ValueError("Invalid debug initialization")
        return pool[initialization], None

    def apply_experience(self, trial_id):
        """Apply a host-validated local patch. The original library and other tasks are never modified."""
        self.check()
        if self.running or not self.debug_active or not self.record["harness"].get("supports_continual_learning"):
            raise ValueError("This task does not accept experience updates")
        row = next((t for t in self.trials if t["id"] == trial_id), None)
        if not row or row["role"] != "debug" or not success(row) or row["program_ok"] is False:
            raise ValueError("Only a successful authorized debug trial can supply experience")
        if any(item["trial_id"] == trial_id for item in self.record["experience_updates"]):
            return deepcopy(self.snapshot)
        branch = [{"entries": self.snapshot, "digest": fingerprint(self.snapshot)}]
        _update(branch, row, None)
        update = branch[-1]
        self.snapshot = update.pop("entries")
        update["trial_id"] = update.pop("episode_id")
        self.record["experience_updates"].append(update)
        self.event("experience.applied", update)
        return deepcopy(self.snapshot)

    def debug_trial(self, callback, initialization, verify, request_id):
        if self.running or not self.debug_active:
            raise ValueError("Debugging is only available between debug trials")
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("Invalid debug request ID")
            if request_id in self.requests:
                func, mode, check, reply = self.requests[request_id]
                if callback is not func or initialization != mode or verify != check or reply is None:
                    raise ValueError("Conflicting or unfinished debug request")
                return deepcopy(reply)
            self.requests[request_id] = (callback, initialization, verify, None)
        if self.remaining <= 0:
            raise ValueError("Debug trial budget exhausted")
        case, expected = self._resolve(initialization)
        row = self._run(case, callback, verify=verify, expected=expected)
        result = {
            "trial_id": row["id"],
            "status": row["status"],
            "success": success(row),
            "program_ok": row["program_ok"],
            "outcome": row["outcome"],
            "trace": public({key: row[key] for key in ("programs", "tools", "failures")}),
        }
        if request_id:
            self.requests[request_id] = (callback, initialization, verify, deepcopy(result))
        return deepcopy(result)

    def _trial_config(self, role, verify, expected):
        self.check()
        limits = deepcopy(self.limits)
        if limits.get("max_task_controls") is not None:
            left = limits["max_task_controls"] - self.controls
            if left <= 0:
                raise Halt("task_controls_budget")
            limits["max_controls"] = min(limits["max_controls"], left)
        if limits.get("max_task_wall_s") is not None:
            left = limits["max_task_wall_s"] - (monotonic() - self.started)
            if left <= 0:
                raise Halt("task_wall_s_budget")
            limits["max_wall_s"] = min(limits["max_wall_s"], left)
        excluded = set()
        if verify or role == "test":
            excluded = {t.get("reset_digest") for t in self.trials}
            excluded.update(t["reset_digest"] for t in self.history if t.get("reset_digest"))
            if None in excluded:
                raise Halt("missing_reset_evidence")
        context = {**self.context, "role": role, "ordinal": len(self.trials) + 1, "verification": verify}
        return {
            **limits,
            "settings": self.settings,
            "context": context,
            "model": self.plan.get("model"),
            "tools": self.plan.get("tools"),
            "protocol": "rigo.harness/v3",
            "continual": self.plan["evaluation"].get("continual", False),
            "id": self.plan["id"],
            "initial_experience_digest": self.record["experience_digest"],
            "excluded_resets": excluded,
            "expected_reset": expected,
        }

    def _run(self, case, callback=None, *, verify=False, expected=None):
        role = "debug" if callback is not None else "test"
        config = self._trial_config(role, verify, expected)
        config["context"]["seed"] = case.get("seed")
        method = self.binding["harness_factory"]
        factory = self.model
        if callback is not None:
            method = lambda: _Candidate(self.binding["harness_factory"](), callback)
            if self.search is None:
                raise ValueError("No active debug context")
            search = self.search
            factory = lambda: search.base
        row = run_trial(
            config,
            case,
            {**self.binding, "artifact": self.artifact},
            self.snapshot,
            self.emit,
            self.cancelled,
            factory,
            method,
            self,
        )
        self.trials.append(row)
        self.controls += row["controls"]
        self.event("trial.completed", row)
        if row["status"] == "cancelled":
            raise Halt("cancelled")
        if row.get("reset_error") or row.get("close_error") or row["task_success"] is None:
            self.blocked = (
                row.get("reset_error") or row.get("close_error") or row.get("error") or "missing_native_score"
            )
        elif row.get("termination_reason") in {"task_model_calls_budget", "task_wall_s_budget"}:
            self.blocked = row["termination_reason"]
        if self.blocked:
            raise Halt(self.blocked)
        return row

    def _prepare(self, method, spec):
        self.check()
        if (
            self.artifact is not None
            or not self.remaining
            or not spec.get("supports_debugging")
            or not callable(getattr(method, "debug_task", None))
        ):
            return
        self.search = _SearchModel(self)
        self.debug_active = True
        start = monotonic()
        try:
            self.artifact = method.debug_task(
                DebugPort(self),
                self.search,
                self.binding["tools"],
                experience=deepcopy(self.snapshot),
                settings=deepcopy(self.settings),
            )
        finally:
            self.debug_active = False
            self.extra_s = max(0.0, monotonic() - start - sum(t["online_s"] + t["finalize_s"] for t in self.trials))
            self.extra_usd = self.search.overhead.metrics()["cost_usd"]
            self.extra_calls = len(self.search.overhead.requests)
        self.artifact = deepcopy(self.artifact)
        if self.artifact and self.binding.get("save_artifact"):
            evidence = deepcopy(self.history + self.trials)
            if evidence:
                evidence[-1].update(
                    debug_overhead_s=self.extra_s,
                    debug_overhead_usd=self.extra_usd,
                    debug_overhead_model_calls=self.extra_calls,
                )
            self.record["artifact"] = self.binding["save_artifact"](deepcopy(self.artifact), evidence)

    def _run_task(self):
        if failure := self.binding.get("binding_error"):
            raise Halt(failure)
        method = self.binding["harness_factory"]()
        spec = harness_spec(method)
        self.record["harness"] = spec
        self._prepare(method, spec)
        if spec.get("requires_artifact") and self.artifact is None:
            raise Halt("artifact_required")
        for case in self.task["test_cases"]:
            self._run(case)
        self.check()
        if any(
            r["task_success"] is None or not r["autonomous"] or r["status"] not in {"completed", "timeout"}
            for r in self.trials
        ):
            return "incomplete"
        return "completed"

    def execute(self):
        self.event("task.started", self.record)
        try:
            status = self._run_task()
        except Exception as exc:
            reason = exc.reason if isinstance(exc, Halt) else str(exc)
            self.record["error"] = reason
            status = "not_delivered" if not any(t["role"] == "test" for t in self.trials) else "incomplete"
            if self.cancelled() or reason == "cancelled":
                status = "cancelled"
        self.record["status"] = status
        return self

    def seal(self, update_s=0.0):
        record = self.record
        combined = self.history + self.trials
        prior = [
            {"online_s": r.get("debug_overhead_s", 0.0), "cost_usd": r.get("debug_overhead_usd", 0.0)}
            for r in self.history
        ]
        extra = max(
            self.extra_s + update_s,
            monotonic() - self.started - sum(t["online_s"] + t["finalize_s"] for t in self.trials),
        )
        overhead = [*prior, {"online_s": extra, "cost_usd": self.extra_usd}]
        record.update(
            trials=combined,
            overhead_s=_total(overhead, "online_s"),
            overhead_usd=_total(overhead, "cost_usd"),
            model_calls=self.model_calls,
            overhead_calls=self.extra_calls + sum(t.get("debug_overhead_model_calls", 0) for t in self.history),
        )
        n = len(self.task["test_cases"])
        record["summary"] = summarize(
            combined,
            n,
            overhead_s=record["overhead_s"],
            overhead_usd=record["overhead_usd"],
            known=self.history_status != "unknown",
            overhead_calls=record["overhead_calls"],
            complete=record["status"] == "completed" and self.history_status == "known",
        )
        record["deployment"] = summarize(
            self.trials,
            n,
            overhead_s=extra,
            overhead_usd=self.extra_usd,
            overhead_calls=self.extra_calls,
            complete=record["status"] == "completed",
        )
        self.event("task.completed", record)
        return record
