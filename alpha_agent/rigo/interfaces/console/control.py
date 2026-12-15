"""Pure live-session transitions, independent of threads and robot state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum


class LiveState(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    AWAITING_APPROVAL = "awaiting_approval"
    MANUAL = "manual"
    STOPPING = "stopping"
    FINISHED = "finished"
    FAILED = "failed"


class AfterCall(StrEnum):
    RUN = "run"
    PAUSE = "pause"
    STEP = "step"


class PendingControl(StrEnum):
    NONE = "none"
    TAKEOVER = "takeover"


class Effect(StrEnum):
    RESOLVE_APPROVAL = "resolve_approval"
    TAKEOVER = "takeover"
    STOP = "stop"
    DISPATCH = "dispatch"
    FINISH = "finish"
    FAULT = "fault"
    EVALUATOR_VIEW = "evaluator_view"


_APPROVAL_COMMANDS = frozenset({"approve", "deny", "edit"})
_AFTER_CALL_COMMANDS = {"pause": AfterCall.PAUSE, "resume": AfterCall.RUN, "step": AfterCall.STEP}
_EFFECT_COMMANDS = {
    "finish": Effect.FINISH,
    "dispatch": Effect.DISPATCH,
    "fault": Effect.FAULT,
    "evaluator_view": Effect.EVALUATOR_VIEW,
}
_TERMINAL = frozenset({LiveState.FINISHED, LiveState.FAILED})


@dataclass(frozen=True)
class LiveControl:
    driver: str
    stage: LiveState = LiveState.STARTING
    after_call: AfterCall = AfterCall.RUN
    pending: PendingControl = PendingControl.NONE

    @property
    def status(self) -> str:
        return self.stage.value if self.stage in _TERMINAL | {LiveState.STARTING} else LiveState.RUNNING.value

    @property
    def paused(self) -> bool:
        return self.after_call != AfterCall.RUN

    @property
    def may_advance(self) -> bool:
        return self.after_call != AfterCall.PAUSE

    @property
    def taking_over(self) -> bool:
        return self.pending == PendingControl.TAKEOVER

    @property
    def stopping(self) -> bool:
        return self.stage == LiveState.STOPPING

    def opened(self) -> LiveControl:
        return self if self.stopping else replace(self, stage=self._active_stage())

    def awaiting_approval(self) -> LiveControl:
        return replace(self, stage=LiveState.AWAITING_APPROVAL)

    def approved(self) -> LiveControl:
        return replace(self, stage=self._active_stage()) if self.stage == LiveState.AWAITING_APPROVAL else self

    def as_manual(self) -> LiveControl:
        return replace(
            self, driver="manual", stage=LiveState.MANUAL, after_call=AfterCall.RUN, pending=PendingControl.NONE
        )

    def stopped(self) -> LiveControl:
        return replace(self, stage=LiveState.STOPPING)

    def finished(self, *, failed: bool = False) -> LiveControl:
        return replace(self, stage=LiveState.FAILED if failed else LiveState.FINISHED)

    def consume_step(self) -> LiveControl:
        return replace(self, after_call=AfterCall.PAUSE) if self.after_call == AfterCall.STEP else self

    def _active_stage(self) -> LiveState:
        if self.driver == "manual":
            return LiveState.MANUAL
        return LiveState.PAUSED if self.paused else LiveState.RUNNING

    def apply(self, command: str) -> tuple[LiveControl, Effect | None]:
        """Return the new control state and the side effect for a browser command."""
        if self.stage in _TERMINAL:
            raise ValueError("This session has finished")
        if command in _APPROVAL_COMMANDS:
            if self.stage not in {LiveState.AWAITING_APPROVAL, LiveState.STOPPING}:
                raise ValueError("The approval is no longer pending")
            return self, Effect.RESOLVE_APPROVAL
        if command in _AFTER_CALL_COMMANDS:
            control = replace(self, after_call=_AFTER_CALL_COMMANDS[command])
            if self.stage in {LiveState.RUNNING, LiveState.PAUSED}:
                control = replace(control, stage=control._active_stage())
            return control, None
        if command == "takeover":
            return replace(self, pending=PendingControl.TAKEOVER), Effect.TAKEOVER
        if command == "stop":
            return self.stopped(), Effect.STOP
        if command == "dispatch" and (self.driver != "manual" or self.stage == LiveState.STARTING):
            raise ValueError("Start a manual run or take over an active run")
        if command == "finish" and self.driver != "manual":
            raise ValueError("Only a manual driver can finish the episode")
        if command == "fault" and self.stage == LiveState.STARTING:
            raise ValueError("A started session and a fault are required")
        if command in _EFFECT_COMMANDS:
            return self, _EFFECT_COMMANDS[command]
        raise ValueError("Unknown console command")
