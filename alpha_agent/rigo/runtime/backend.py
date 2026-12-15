"""Keep native actions behind the verifier's per-call execution envelope."""

from ..contracts.backend import bind_backend
from .execution import run_bounded


class BoundBackend:
    """Translate verifier limits for existing simulation and bounded backends."""

    def __init__(self, backend, *, simulation):
        self.backend = backend
        self.binding = bind_backend(backend)
        self.simulation = simulation
        self.active = None
        self.raw = None

    @property
    def capabilities(self):
        return self.backend.capabilities

    def reset(self, case):
        self.raw = self.backend.reset(case)
        return self.raw

    def observe(self):
        self.raw = self.backend.observe()
        return self.raw

    def execute(self, name, args, *, max_controls):
        if self.active is None:
            raise RuntimeError("Native execution requires a verified action")
        envelope, lease = self.active
        return run_bounded(
            self.backend,
            self.binding.optional.get("execute_bounded"),
            name,
            args,
            max_controls=max_controls,
            envelope=envelope,
            lease=lease,
            simulation=self.simulation,
        )
