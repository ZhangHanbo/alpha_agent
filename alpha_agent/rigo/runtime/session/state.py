"""Allowed embodiment transitions in the verified execution lifecycle."""

from enum import StrEnum

from ...contracts import EmbodimentState as State


class Transition(StrEnum):
    START = "start"
    SETTLE = "settle"
    FAULT = "fault"
    HALT = "halt"
    RECOVER = "recover"


_TRANSITIONS = {
    (State.READY, Transition.START): State.EXECUTING,
    (State.FAULTED, Transition.START): State.EXECUTING,
    (State.EXECUTING, Transition.FAULT): State.FAULTED,
    (State.EXECUTING, Transition.HALT): State.HALTED,
    (State.FAULTED, Transition.HALT): State.HALTED,
    (State.READY, Transition.HALT): State.HALTED,
    (State.HALTED, Transition.HALT): State.HALTED,
    (State.FAULTED, Transition.RECOVER): State.READY,
}


class EmbodimentStateMachine:
    def __init__(self) -> None:
        self.state = State.READY
        self._origin = State.READY

    def apply(self, event: Transition) -> None:
        if event is Transition.SETTLE and self.state is State.EXECUTING:
            self.state = self._origin
            return
        try:
            target = _TRANSITIONS[self.state, event]
        except KeyError as error:
            raise RuntimeError(f"Invalid embodiment transition: {self.state} / {event}") from error
        if event is Transition.START:
            self._origin = self.state
        self.state = target
