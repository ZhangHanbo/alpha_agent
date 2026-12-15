"""Preserve a backend's optional capabilities when decorating its required calls."""

from ..contracts.backend import bind_backend


class BackendDecorator:
    def __init__(self, backend):
        self.backend = backend
        self.binding = bind_backend(backend)

    @property
    def identity(self):
        return self.backend.identity

    @property
    def capabilities(self):
        return self.backend.capabilities

    @property
    def embodiment(self):
        return self.binding.describe("embodiment")

    @property
    def case_identity(self):
        return self.binding.case_identity()

    @property
    def tool_overrides(self):
        return self.binding.describe("tool_overrides") or {}

    def __getattr__(self, name):
        if operation := self.binding.optional.get(name):
            return operation
        raise AttributeError(name)

    def close(self):
        self.backend.close()
