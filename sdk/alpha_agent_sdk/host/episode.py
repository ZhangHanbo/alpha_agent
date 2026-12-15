"""A single-use simulation context. Rigo owns all scoring and dispatch."""

from typing import Any, Self

from ..contracts import ContractError, EpisodeResult, EpisodeView, RemainingBudget, TurnResult


class Episode:
    """Use with Rigo.episode in a with block. Abandonment seals an incomplete bundle."""

    def __init__(self, context: Any):
        self._context = context
        self._handle: Any = None
        self._closed = False
        self._result: EpisodeResult | None = None

    def __enter__(self) -> Self:
        if self._closed or self._handle is not None:
            raise ContractError("Episode contexts are single-use")
        self._handle = self._context.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        if not self._closed and self._handle is not None:
            self._closed = True
            self._context.__exit__(*exc)

    def _active(self) -> Any:
        if self._closed or self._handle is None:
            raise ContractError("Enter the episode context before using it")
        return self._handle

    @property
    def id(self) -> str:
        return self._active().id

    @property
    def finished(self) -> bool:
        return self._closed or bool(self._handle and self._handle.finished)

    @property
    def budgets(self) -> RemainingBudget:
        return RemainingBudget.from_dict(self._active().budgets)

    def observe(self) -> EpisodeView:
        """Read the public view without consuming a tool call."""
        return EpisodeView.from_dict(self._active().observe())

    def call(
        self,
        tool: str,
        args: dict,
        *,
        observation_id: str,
        intent: dict | None = None,
        phase: str = "commit",
        proposal_id: str | None = None,
    ) -> TurnResult:
        """Dispatch one bound tool against the exact observation used for the decision."""
        if self.finished:
            raise ContractError("Episode already finished")
        data = self._active().call(
            tool, args, observation_id=observation_id, intent=intent, phase=phase, proposal_id=proposal_id
        )
        return TurnResult.from_dict(data)

    def finish(self, *, reason: str = "policy_stop") -> EpisodeResult:
        """Persist the native score once. Repeated calls return the original result."""
        if self._result is None:
            self._result = EpisodeResult.from_dict(self._active().finish(reason))
        return self._result

    def close(self) -> None:
        """Release resources. An open episode without finish is marked incomplete."""
        self.__exit__(None, None, None)
        self._closed = True
