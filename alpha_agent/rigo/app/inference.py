"""The host owns named API profiles and creates inference clients."""

from ..drivers.chat import ChatClient, ChatProfile
from .config import local_settings


def _api_profiles(local):
    values, _ = local_settings(local)
    profiles = values.get("api_models", {})
    if not isinstance(profiles, dict):
        raise ValueError("api_models must be an object of named model profiles")
    return profiles


def api_profile_names(local=None):
    """List configured names without resolving credentials or opening connections."""
    return sorted(name for name, profile in _api_profiles(local).items() if name and isinstance(profile, dict))


def api_client(name, local=None, *, factory=None):
    """Resolve a host-owned API client from its portable name."""
    profile = _api_profiles(local).get(name) if isinstance(name, str) and name else None
    if not isinstance(profile, dict):
        raise ValueError(f"Unknown API model profile {name!r}")
    options = dict(profile)
    transport = options.pop("transport", "commercial_api")
    try:
        if transport == "codex_cli":
            from ..drivers.codex_cli import CodexClient, CodexProfile

            return CodexClient(CodexProfile(**options))
        if transport not in ("vllm", "commercial_api"):
            raise ValueError("Model transport must be codex_cli, vllm or commercial_api")
        client = (factory or ChatClient)(ChatProfile(**options))
        if "transport" in profile:
            client.transport_kind = transport
        return client
    except TypeError as error:
        raise ValueError(f"Invalid API model profile {name!r}: {error}") from error
