"""SDK failures. Invalid native actions and task failures remain receipts."""


class SDKError(RuntimeError):
    """A requested SDK operation could not be performed."""


class MissingDependencyError(SDKError, ImportError):
    """A feature needs an optional runtime."""


class ContractError(SDKError, ValueError):
    """The received payload is inconsistent with the selected contract."""


class PolicyError(SDKError):
    """A learned policy connection or stream is unavailable."""
