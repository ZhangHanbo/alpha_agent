"""One serialized, versioned episode for Python and MCP clients."""

from copy import deepcopy
from threading import RLock
from uuid import uuid4
from time import monotonic

from ...contracts.events import EventKind
from ..belief import Belief
from ..verify.learned import LearnedGate
from ...contracts import (
    CONTRACT_VERSION,
    AutonomyMode,
    Decision,
    ExecutionReport,
    Receipt,
    ToolCall,
    TraceTurn,
    Verdict,
    Verification,
)
from ...core.digest import fingerprint
from ..tools.registry import ResolvedToolSet
from ..tools.reliability import ToolCircuitBreaker, validate_reliability_card
from ..verify import PRE_PHASES, PreActionVerifier
from ..verify.workspace import SafetyPolicy
from ..backend import BoundBackend
from ..execution import ControlExecution
from ..mobile import public_mobile_evidence
from ..observation import public_robot
from .budgets import Budgets
from .options import (
    PROMPT_VERSION as PROMPT_VERSION,
    SessionHooks,
    SessionLimits,
    SessionPolicy,
    SessionServices,
    section,
)
from .pipeline import run_call
from .proposals import ProposalBook
from .state import EmbodimentStateMachine, Transition
from .turns import TurnLog


def _early_verdicts(layer, reason):
    return [
        {"layer": phase, "decision": "deny", "reason": reason}
        if phase == layer
        else {"layer": phase, "decision": "allow", "reason": "not_reached", "advisory": True}
        for phase in PRE_PHASES
    ]


class EpisodeSession:
    """Own one reset and make every effect pass the same pre/post verification path."""

    def __init__(
        self,
        backend,
        case,
        *,
        tools=None,
        limits=None,
        policy=None,
        hooks=None,
        services=None,
        trial_scope: tuple[str, str] | None = None,
        **legacy,
    ):
        profile = legacy.pop("profile", "manipulation") if tools is None else tools
        limits = section(SessionLimits, limits, legacy)
        policy = section(SessionPolicy, policy, legacy)
        hooks = section(SessionHooks, hooks, legacy)
        services = section(SessionServices, services, legacy)
        if legacy:
            raise TypeError(f"Unknown session options: {', '.join(sorted(legacy))}")
        if policy.simulation is not True:
            raise ValueError("EpisodeSession requires a simulator. Attach a read-only CAP session with rigo live.")
        self._learned_gate = LearnedGate(profile)
        self._configure(backend, case, profile, limits, policy, hooks, services)
        # A v2 Trial owns a fresh session, with its parent Episode's accounting ID.
        self.trial_id = None
        if trial_scope is not None:
            if (
                not isinstance(trial_scope, tuple)
                or len(trial_scope) != 2
                or any(not isinstance(v, str) or not v.strip() for v in trial_scope)
            ):
                raise ValueError("Trial scope requires an episode_id and a trial_id")
            self.episode_id, self.trial_id = trial_scope
            self._dispatcher.view.trial_id = self.trial_id
        self._reset(case)

    def _configure(self, backend, case, profile, limits, policy, hooks, services):
        self._lock = RLock()
        self._event_sink, self._event_clock = hooks.event_sink, hooks.event_clock
        self._agent_sink = hooks.agent_sink
        self._step_approver = hooks.step_approver
        self._finish_logged = False
        self._backend = backend
        self._bound = BoundBackend(backend, simulation=policy.simulation)
        self._simulation = policy.simulation
        tool_overrides = self._bound.binding.describe("tool_overrides") or {}
        self._budget = Budgets(limits)
        self._dispatcher = ControlExecution(
            self._bound,
            profile,
            max_controls=limits.max_controls,
            max_controls_per_call=limits.max_controls_per_call,
            segmenter=services.segmenter,
            named_target_tools=[name for name, spec in tool_overrides.items() if spec.get("named_targets")],
            control_budget=self._budget.control,
        )
        self._safety = policy.safety if isinstance(policy.safety, SafetyPolicy) else SafetyPolicy(policy.safety)
        self._tool_set = ResolvedToolSet(self._dispatcher.resolved, limits.max_controls_per_call, tool_overrides)
        self.specs = self._tool_set.specs
        self._mode, self._ceiling = AutonomyMode(policy.mode), AutonomyMode(policy.ceiling)
        self._allow_irreversible, self._approver = policy.allow_irreversible, hooks.approver
        self._verifier = services.verifier or PreActionVerifier()
        self._prompt_sha256 = services.prompt_sha256
        self.episode_id = uuid4().hex
        self._case_id = case["id"]
        self._task_instruction = case.get("extension_instruction")
        self._annex = services.annex
        self._reliability = services.reliability or {}
        if set(self._reliability) - self.specs.keys():
            raise ValueError("Reliability cards must name resolved tools")
        for name, card in self._reliability.items():
            validate_reliability_card(card, tool=name, version=self.specs[name].version)
        self._breaker = ToolCircuitBreaker()
        self._embodiment = deepcopy(self._bound.binding.describe("embodiment") or {})
        self._turn_log = TurnLog()
        self._last_expectation: list[dict] = []
        self._proposals = ProposalBook()
        self._machine, self._reason = EmbodimentStateMachine(), None
        self._error = None
        self._trace_annex = None

    def _reset(self, case):
        self._budget.started = monotonic()
        self.event(
            EventKind.SESSION_STARTED,
            {"mode": self._mode.value, "managed_ceiling": self._ceiling.value},
            sim_step=0,
            sim_time_s=0.0,
        )
        self._dispatcher.reset(case)
        self._case_identity = deepcopy(self._bound.binding.case_identity() or {})
        events = self._bound.binding.optional.get("events_since_last_turn")
        if self._annex and events:
            initial = events()
            self._annex.begin(faults=initial)
            for fault in initial:
                self.event(EventKind.FAULT_INJECTED, fault, channel="evaluator")
        self.belief = Belief()
        self.belief.observe(self.observation)
        self._score = self._native_score()
        self._boundary()
        self.event(
            EventKind.OBSERVATION_CAPTURED, {"observation_id": self.observation["id"]}, sim_step=0, sim_time_s=0.0
        )

    def event(self, kind, payload, *, request_id=None, channel="public", **clock):
        if self._event_sink is not None:
            if not clock and self._event_clock is not None:
                clock = self._event_clock()
            self._event_sink(kind, payload, request_id=request_id, channel=channel, **clock)

    def record_sample(self, request_id, sample, latency_s):
        if self._agent_sink is not None and sample is not None:
            self._agent_sink("local.jsonl", {"request_id": request_id, "latency_s": latency_s, "sample": sample})

    @property
    def observation(self):
        public = self._dispatcher.observation
        observation = {**public, "robot": public_robot(self._bound.raw)}
        if self._task_instruction is not None:
            observation["instruction"] = self._task_instruction
        if self._dispatcher.mobile:
            observation.update(public_mobile_evidence(self._bound.raw))
        elif "fixtures" in self._bound.raw:
            observation["fixtures"] = deepcopy(self._bound.raw["fixtures"])
        return observation

    @property
    def history(self):
        return self._turn_log.history

    @property
    def simulation(self):
        return self._simulation

    @property
    def controls(self):
        return self._budget.control.used

    @property
    def finished(self):
        return self._reason is not None

    @property
    def tool_profile_sha256(self):
        return fingerprint(
            {
                "contract": CONTRACT_VERSION,
                "resolved": self._dispatcher.resolved.digest,
                "specs": [spec.to_dict() for spec in self.specs.values()],
            }
        )

    @property
    def provenance(self):
        return {
            **({"trial_id": self.trial_id} if self.trial_id is not None else {}),
            "contract": CONTRACT_VERSION,
            "tool_profile_sha256": self.tool_profile_sha256,
            "embodiment_sha256": fingerprint(self._embodiment),
            "case_identity_sha256": fingerprint(self._case_identity),
            "prompt_sha256": self._prompt_sha256,
            "reliability_sha256": fingerprint(self._reliability),
            "mode": self._mode.value,
            "managed_ceiling": self._ceiling.value,
        }

    @property
    def _state(self):
        return self._machine.state.value

    @property
    def _started(self):
        return self._budget.started

    @_started.setter
    def _started(self, value):
        self._budget.started = value

    @property
    def budgets(self):
        return self._budget.remaining(calls=len(self.history) + self._turn_log.malformed, controls=self.controls)

    def context(self):
        with self._lock:
            return {
                "contract": CONTRACT_VERSION,
                "observation": self.observation,
                "mode": self._mode.value,
                "state": self._state,
                "embodiment": deepcopy(self._embodiment),
                "budgets": self.budgets,
                "belief": self.belief.summary(384),
                "tools": [
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                        "effect": spec.effect.value,
                        "tool_state": self._breaker.state(spec.name),
                        "reliability": self._reliability.get(spec.name, {}),
                    }
                    for spec in self.specs.values()
                    if self._breaker.state(spec.name) != "disabled"
                ],
                "last_receipt": deepcopy(self._turn_log.history[-1]["receipt"]) if self._turn_log.history else None,
            }

    def describe_tool(self, name):
        if name not in self.specs:
            raise ValueError("tool_unavailable")
        return {
            "spec": self.specs[name].to_dict(),
            "reliability": deepcopy(self._reliability.get(name)),
            "state": self._breaker.state(name),
        }

    def inject_fault(self, fault):
        with self._lock:
            inject = self._bound.binding.optional.get("inject_fault")
            if self.finished or inject is None:
                raise ValueError("The current session cannot accept faults")
            result = inject(fault)
            if self._annex is not None:
                self._annex.schedule(result)
            self.event(EventKind.FAULT_SCHEDULED, result, channel="evaluator")
            return result

    def evaluate_terminal(self):
        """Advance a deferred native judge only after the policy has relinquished control."""
        with self._lock:
            if self._error or self._reason == "operator_stop" or not self._score.get("requires_terminal"):
                return
            score = self._native_score(terminal=True)
            controls = score["control_steps"]
            if type(controls) is not int or not self.controls <= controls <= self._budget.control.maximum:
                raise RuntimeError("Terminal evaluation exceeded the native control budget")
            self._budget.control.used = controls
            self._score = score

    def _native_score(self, *, terminal=False):
        score = self._backend.evaluate_terminal() if terminal else self._backend.score()
        if not isinstance(score, dict) or any(
            type(score.get(key)) is not bool for key in ("success", "terminated", "truncated")
        ):
            raise RuntimeError("Backend returned an invalid native score")
        return score

    def _boundary(self):
        if self._score["terminated"] or self._score["truncated"] or self.budgets["controls"] <= 0:
            self._reason = "native_boundary"
        elif self.budgets["calls"] <= 0:
            self._reason = "call_budget"
        elif self.budgets["wall_s"] <= 0:
            self._reason = "wall_budget"

    def _halt(self, reason, error=None):
        self._machine.apply(Transition.HALT)
        self._reason = reason
        if error is not None:
            self._error = error

    def _receipt(
        self, call, status, verdicts, *, reason=None, execution=None, verification=None, claims=(), proposal=None
    ) -> Receipt:
        return Receipt(
            request_id=call.request_id if call else None,
            status=status,
            observation_id=self.observation["id"],
            verdicts=tuple(Verdict(**item) for item in verdicts),
            execution=execution if execution is not None else ExecutionReport(stop=reason or "not_started"),
            verification=verification if verification is not None else Verification(),
            claims=tuple(claims),
            state=self._machine.state,
            budgets=self.budgets,
            reason=reason or None,
            proposal=proposal,
        )

    def _reject(self, call, layer, reason):
        return self._receipt(call, "rejected", _early_verdicts(layer, reason), reason=reason).to_dict()

    def dispatch(self, value, *, sample=None, policy_observation=None):
        with self._lock:
            try:
                call = value if isinstance(value, ToolCall) else ToolCall.from_dict(value)
                digest = fingerprint(call.to_dict())
            except (TypeError, ValueError, KeyError):
                if not self.finished:
                    self._turn_log.malformed += 1
                    self._boundary()
                return self._reject(None, "schema", "malformed_call")
            entry = self._turn_log.requests.get(call.request_id)
            if entry is not None:
                if entry[0] == digest:
                    return deepcopy(entry[1])
                return self._reject(call, "schema", "request_id_conflict")
            if not self.finished:
                self._boundary()
            if self.finished:
                return self._reject(call, "freshness", "episode_finished")

            before = self.observation
            tools_before = self.context()["tools"]
            started = monotonic()
            self.event(EventKind.CALL_RECEIVED, {"call": call.to_dict()}, request_id=call.request_id)
            outcome = run_call(self, call, before)
            decision, source = self._turn_log.decision(call)
            turn = TraceTurn(
                context_ref=before["id"],
                call=call,
                decision=decision,
                decision_source=source,
                receipt=outcome,
                belief_revision=self.belief.revision,
                sample=sample,
                observation=policy_observation if policy_observation is not None else before,
                tools=tools_before,
            )
            receipt = self._turn_log.record(self, turn, before, started)
            if not self.finished:
                self._boundary()
            self._turn_log.requests[call.request_id] = (digest, deepcopy(receipt))
            return receipt

    def _safe_recovery(self, call):
        definition = self._tool_set.definition(call.tool)
        if not definition or not definition.recovers_to_safe_pose or call.args.get("mode", "absolute") != "absolute":
            return False
        poses = self._embodiment.get("safe_poses", {})
        pose = poses.get(call.args.get("arm"))
        return (
            isinstance(pose, dict)
            and pose.get("frame", "world") == call.args.get("frame", "world")
            and pose.get("position") == call.args.get("position")
        )

    def finish(self, reason="policy_stop", *, error=None, sample=None, policy_observation=None):
        with self._lock:
            if not self.finished and sample is not None:
                self._turn_log.history.append(
                    TraceTurn(
                        context_ref=self.observation["id"],
                        call=None,
                        decision=Decision.ESCALATE if reason == "escalated" else Decision.FINISH,
                        receipt=self._receipt(None, "ok", [], reason=reason),
                        belief_revision=self.belief.revision,
                        sample=sample,
                        timing={"elapsed_s": 0.0},
                        observation=policy_observation if policy_observation is not None else self.observation,
                        tools=self.context()["tools"],
                    ).to_dict()
                )
            if not self.finished and error is not None:
                self._error = str(error)
            self._reason = self._reason or reason
            cost = {
                "calls": len(self._turn_log.history) + self._turn_log.malformed,
                "controls": self.controls,
                "wall_s": monotonic() - self._started,
            }
            last = next(
                (t["receipt"] for t in reversed(self._turn_log.history) if t.get("call") and t.get("receipt")), {}
            )
            result = {
                "episode_id": self.episode_id,
                "execution_status": "infrastructure_error" if self._error else last.get("status", "no_execution"),
                "verification": (last.get("verification") or {}).get("verdict", "inconclusive"),
                "termination_reason": self._reason,
                "task_success": None if self._error or self._score.get("scored") is False else self._score["success"],
                "case_id": self._case_id,
                "status": "infrastructure_error" if self._error else "completed",
                "reason": self._reason,
                "score": dict(self._score),
                "calls": len(self._turn_log.history),
                "controls": self.controls,
                "elapsed_s": cost["wall_s"],
                "malformed_calls": self._turn_log.malformed,
                "history": list(self._turn_log.history),
                **self.provenance,
            }
            if self._error:
                result["error"] = self._error
            if self._annex and self._trace_annex is None:
                self._trace_annex = self._annex.result(self._score, status=result["status"], cost=cost)
            if self._trace_annex is not None:
                result["evaluator_annex"] = self._trace_annex
            if not self._finish_logged:
                self.event(
                    EventKind.SESSION_FINISHED, {key: result[key] for key in ("status", "reason", "calls", "controls")}
                )
                self._finish_logged = True
            return result
