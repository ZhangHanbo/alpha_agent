"""One reset, one native measurement, one immutable trial receipt."""

from contextlib import nullcontext
from copy import deepcopy
from time import monotonic

from ...core.digest import fingerprint
from ..episode import Episode, EpisodePort
from ..experiment import _run
from ..metrics import MeteredModel
from ..protocol import Halt, public
from .quality import TrialRecovery, classify


def _public_view(result):
    if "episode_finished" in result:
        result["trial_finished"] = result.pop("episode_finished")
    return result


class TrialPort(EpisodePort):
    """The trusted method and the isolated program runner receive this capability."""

    def run_policy(self, artifact, *, request_id=None):
        return super().run_policy(artifact, request_id=request_id)

    def observe(self):
        return _public_view(super().observe())

    def call(self, tool, args, *, observation_id, request_id=None, **kwargs):
        return _public_view(super().call(tool, args, observation_id=observation_id, request_id=request_id, **kwargs))

    def finish(self):
        super().finish()
        return {"trial_finished": True}


class TaskMeter(MeteredModel):
    """Enforce task-level inference limits before a denied call reaches the ledger."""

    def __init__(self, model, owner, task):
        super().__init__(model, owner)
        self.task = task

    def complete(self, messages, **kwargs):
        self._episode.check()
        self.task.check()
        maximum = self.task.limits.get("max_task_model_calls")
        if maximum is not None and self.task.model_calls >= maximum:
            raise Halt("task_model_calls_budget")
        self.task.model_calls += 1
        return super().complete(messages, **kwargs)


class ContinuousTrial(Episode):
    """Reuse the single-worker execution machinery without v2 revision or restart admission."""

    @staticmethod
    def _initial_code(artifact):
        # Live session state is data. It never authorizes execution through run_policy.
        if isinstance(artifact, dict) and "session_snapshot" in artifact:
            snapshot = artifact["session_snapshot"]
            if len(artifact) != 1 or not isinstance(snapshot, dict) or not snapshot:
                raise ValueError("Provide only a nonempty session_snapshot object")
            fingerprint(snapshot)
            return "", None
        return Episode._initial_code(artifact)

    def __init__(self, config, case, binding, snapshot, emit, cancelled, monitor):
        self.task_monitor = monitor
        super().__init__(
            config, case, 0, binding["backend_factory"], binding["tools"], binding.get("artifact"), emit, cancelled
        )
        self.port = TrialPort(self)
        self.recovery = TrialRecovery(self)
        self.context = config["context"]
        self.expected_reset = config.get("expected_reset")
        self.excluded_resets = config.get("excluded_resets", set())
        self.row.update(
            failures=[],
            experience_digest=fingerprint(snapshot),
            initial_experience_digest=config["initial_experience_digest"],
        )
        self.complete_evidence = False

    def _make_model(self, model):
        return TaskMeter(model, self, self.task_monitor)

    def budget(self):
        left = super().budget()
        del left["revisions"]
        return left

    def debugging(self, since=None):
        return nullcontext()

    def _program_switch(self):
        # A patch in the middle of a trial cannot close an unresolved failure.
        pass

    def _admit(self, artifact, mode, changed):
        if mode != "continue" or self.in_program or self.finished:
            raise ValueError("Only a continuous, active trial accepts a program")
        self._validate(artifact)

    def _step_completed(self, name, receipt):
        verdict = receipt.get("verification") or {}
        if receipt.get("status") != "ok" or verdict.get("verdict") == "violated":
            return False
        definition = getattr(self.tools, "descriptors", {}).get(name, {})
        required = verdict.get("required", False) or definition.get("requires_verification", False)
        return not required or verdict.get("verdict") == "met"

    def _annotate_tool(self, entry, receipt):
        entry["explicit_effect"] = bool((receipt.get("verification") or {}).get("effect_id"))
        for key in ("critical", "irreversible", "failure_terminal", "requires_intervention"):
            if receipt.get(key) is True:
                entry[key] = True

    def _record_outcome(self, outcome, record, hosted_skill):
        reply = super()._record_outcome(outcome, record, hosted_skill)
        if not hosted_skill:
            events = outcome.get("tool_events") or []
            if outcome.get("evidence_complete") is False or (
                outcome.get("tool_calls", 0) > len(events) and not outcome.get("evidence_complete")
            ):
                self.complete_evidence = False
            record["tool_events"] = [
                self.recovery.program_event(public(item), f"{record['request_id']}:{index}")
                for index, item in enumerate(events)
            ]
        if outcome.get("program_ok") is False:
            self.recovery.program_event(
                {"name": "program", "status": "failed", "error": reply.get("error"), "effect_id": "program_execution"},
                record["request_id"],
            )
        elif not hosted_skill:
            self.recovery.program_event(
                {
                    "name": "program",
                    "status": "ok",
                    "effect_id": "program_execution",
                    "read_only": bool(record["tool_events"]) or self.step == record["start_step"],
                    "start_step": record["start_step"],
                    "step": self.step,
                },
                record["request_id"],
            )
        return reply

    def _run_harness(self, harness):
        if bind := getattr(harness, "bind_trial", None):
            bind(seed=self.row["seed"])
        return harness.run_trial

    def event(self, kind, data):
        if kind in {"episode.started", "episode.completed", "trial.completed"}:
            return
        trial_id = self.trial.get("id")
        if kind == "trial.started":
            data = {"id": trial_id}
        elif kind == "trial.ready":
            digest = self.row.get("reset_digest")
            if self.expected_reset and digest != self.expected_reset:
                self._reject_reset("Repeat requires the previous realized initial state")
            if self.excluded_resets and (not digest or digest in self.excluded_resets):
                self._reject_reset("Independent trials require distinct realized initial states")
            self.complete_evidence = bool(getattr(self.backend, "evidence_complete", False))
        if self.emit:
            event = {
                **self.context,
                "trial_id": trial_id,
                "step": self.step,
                "elapsed_s": monotonic() - self.started,
                **data,
            }
            self.emit(kind, deepcopy(event))

    def _reject_reset(self, message):
        self.trial.update(reset_error=message, ready=False)
        raise ValueError(message)

    def _record_metrics(self):
        observed = self.row["recoveries"]
        super()._record_metrics()
        self.row["recoveries"] = observed
        if self.row["outcome"].get("audit") == "private_program_changes_unobservable":
            self.complete_evidence = False
            self.row["revisions"] = None

    def seal(self):
        row = deepcopy(self.row)
        for field in ("episode_id", "episode_role", "trials", "revision_limit", "case", "debug_s"):
            row.pop(field, None)
        row["limits"].pop("max_revisions_per_episode", None)
        row.update(deepcopy(self.trial))
        row.update(self.context)
        row["trial_id"] = row["id"]
        row["initialization"] = self.row["case"]
        row["case_id"] = row["initialization"].get("case_id", row["initialization"].get("id"))
        row["init_mode"] = row["initialization"].get("init_mode")
        row.setdefault("videos", [])
        for program in row.get("programs", []):
            row["videos"].extend(clip for clip in program.get("videos", []) if clip not in row["videos"])
        classify(row, self.complete_evidence)
        return row


def run_trial(config, case, binding, snapshot, emit, cancelled, model_factory, harness_factory, monitor):
    host = ContinuousTrial(config, case, binding, snapshot, emit, cancelled, monitor)
    monitor.running = host
    try:
        _run(host, config, harness_factory, model_factory, deepcopy(snapshot))
    finally:
        monitor.running = None
    if not host.trial or host.trial["reset_s"] is None:
        # Model construction or cancellation before reset does not fabricate a trial.
        if host.trial:
            host.event("trial.not_initialized", {"reason": host.row["termination_reason"]})
        raise Halt(host.row.get("error") or host.row["termination_reason"])
    return host.seal()
