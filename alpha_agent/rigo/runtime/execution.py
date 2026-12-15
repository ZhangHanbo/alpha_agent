"""Bound native execution and control accounting shared by Rigo sessions."""

from dataclasses import dataclass
from time import monotonic

from ..core.errors import InvalidCall
from .tools.definitions import MOBILE_REFS, ResolvedTools, resolve
from .grounding import Grounding
from .observation import ObservationView


@dataclass
class ControlBudget:
    maximum: int
    per_call: int
    used: int = 0


def run_bounded(backend, bounded, name, args, *, max_controls, envelope, lease, simulation=True, check_deadline=True):
    if check_deadline and monotonic() >= lease["expires_monotonic"]:
        return {"status": "failed", "controls": 0, "reason": "motion_lease_expired"}
    maximum = min(max_controls, envelope.get("max_controls", max_controls))
    if bounded is not None:
        return bounded(name, args, max_controls=maximum, envelope=envelope, lease=lease)
    if lease.get("require_native_bounded"):
        return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
    if not simulation:
        raise RuntimeError("Hardware backend requires native envelope enforcement")
    if lease.get("require_control_rate") or {"max_speed_mps", "max_force_n"} & envelope.keys():
        return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
    return backend.execute(name, args, max_controls=maximum)


class ControlExecution:
    """Observe and execute certified calls. Admission belongs to the caller."""

    def __init__(
        self,
        adapter,
        profile="manipulation",
        *,
        max_controls,
        max_controls_per_call=400,
        segmenter=None,
        safety=None,
        named_target_tools=(),
        control_budget=None,
    ):
        from .verify.workspace import SafetyPolicy

        if min(max_controls, max_controls_per_call) < 1:
            raise ValueError("Control budgets must be positive")
        self.adapter = adapter
        self.resolved = profile if isinstance(profile, ResolvedTools) else resolve(profile, adapter.capabilities)
        self.tools = self.resolved.schemas
        self._definitions = {tool.name: tool for tool in self.resolved.tools}
        self.allowed = set(self._definitions)
        self.mobile = bool(self.allowed.intersection(MOBILE_REFS))
        self.control_budget = control_budget or ControlBudget(max_controls, max_controls_per_call)
        self.safety = safety if safety is None or isinstance(safety, SafetyPolicy) else SafetyPolicy(safety)
        self.view = ObservationView()
        self.grounding = Grounding(
            self.view, segmenter=segmenter, named_target_tools=named_target_tools, mobile=self.mobile
        )
        self.execution_error = None

    @property
    def observation(self):
        return self.view.observation

    @property
    def controls(self):
        return self.control_budget.used

    @controls.setter
    def controls(self, value):
        self.control_budget.used = value

    @property
    def max_controls(self):
        return self.control_budget.maximum

    @property
    def max_controls_per_call(self):
        return self.control_budget.per_call

    def reset(self, case):
        self.controls = 0
        self.view.reset()
        self.execution_error = None
        self.grounding.clear()
        self._capture(self.adapter.reset(case), 0)
        return self.observation

    def ground_arguments(self, args, name=None):
        return self.grounding.ground_arguments(args, name)

    def _capture(self, raw, revision):
        self.view.capture(raw, revision, include_robot=self.safety is not None and self.safety.workspace is not None)

    def _native_tool(self, name, args):
        definition = self._definitions[name]
        if definition.planner:
            result = self.adapter.execute(name, args, max_controls=0)
            if result.get("controls") != 0 or result.get("status") not in {"ok", "failed"}:
                raise RuntimeError("A planner violated its zero-control contract")
            return result
        remaining = min(self.max_controls - self.controls, self.max_controls_per_call)
        if remaining <= 0:
            raise InvalidCall("control_budget_exhausted")
        native_args = self.ground_arguments(args, name)
        if limit_arg := definition.control_limit_arg:
            remaining = min(remaining, args[limit_arg])
            native_args[limit_arg] = remaining
        safety = {}
        if self.safety is not None:
            if self.safety.workspace is not None and definition.default_frame is not None:
                native_args.setdefault("frame", definition.default_frame)
            decision = self.safety.assess(name, native_args, self.observation, self.view.robot)
            safety["safety"] = decision
            if decision["decision"] == "deny":
                return {"status": "rejected", "controls": 0, "reason": decision["reason"], **safety}
        previous_controls = self.controls
        try:
            result = self.adapter.execute(name, native_args, max_controls=remaining)
            if type(result.get("controls")) is not int or not 0 <= result["controls"] <= remaining:
                raise RuntimeError("Adapter returned invalid native control accounting")
            if result.get("status") not in {"ok", "failed"}:
                raise RuntimeError("Adapter returned an invalid tool outcome")
            self.controls += result["controls"]
            self._capture(self.adapter.observe(), self.view.revision + 1)
        except Exception as error:
            self.execution_error = error
            self.view.mark_stale()
            return {
                "status": "interrupted",
                "controls": self.controls - previous_controls,
                "reason": "execution_outcome_unknown",
                **safety,
            }
        finally:
            self.grounding.clear()
        receipt = {key: result[key] for key in ("status", "controls", "reason", "evidence") if key in result}
        return {**receipt, **safety}

    def execute_verified(self, name, args):
        """Apply a verified call. The episode owns admission and request identity."""
        try:
            if host := self._definitions[name].host:
                receipt = {"status": "ok", "controls": 0, "evidence": host(self.grounding, args)}
            else:
                receipt = self._native_tool(name, args)
        except InvalidCall as error:
            receipt = {"status": "rejected", "controls": 0, "reason": str(error)}
        except Exception as error:
            self.execution_error = error
            receipt = {"status": "interrupted", "controls": 0, "reason": "tool_execution_error"}
        receipt["observation_id"] = self.observation["id"]
        return receipt
