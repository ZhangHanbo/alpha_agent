"""Errors shared by Rigo's application, worker, and transports."""


class RigoError(Exception):
    """Base class for Rigo failures."""


class ConfigError(RigoError, ValueError):
    """Invalid application configuration."""


class ContractError(RigoError, ValueError):
    """Invalid contract data."""


class InvalidCall(ContractError):
    """A validated tool call cannot be applied to the current observation."""


class BackendError(RigoError, RuntimeError):
    """A backend operation failed."""


class WorkerTimeout(BackendError, TimeoutError):
    """A worker missed the RPC deadline."""


class WorkerExited(BackendError):
    """A worker closed its RPC connection before replying."""


class RemoteError(BackendError):
    """A worker operation raised in the child interpreter."""

    def __init__(self, method: str, remote_type: str, message: str, traceback: str) -> None:
        super().__init__(f"Worker {method} failed: {remote_type}: {message}")
        self.method = method
        self.remote_type = remote_type
        self.remote_message = message
        self.remote_traceback = traceback


class ControlAbort(RigoError, RuntimeError):
    """Stop before the next native control tick."""


class VerifierUnavailable(RigoError, RuntimeError):
    """Verification could not establish its required checks."""


class BundleError(RigoError, ValueError):
    """An episode bundle is invalid or inconsistent."""
