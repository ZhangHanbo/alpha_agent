"""Discover reviewed components, manage digest-bound wheels and borrow read-only sessions."""

from pathlib import Path
from typing import Any

from . import _binding
from .._registration import check_model, hosted_description, valid_label
from ..contracts import (
    ContractError,
    HostedHarness,
    ModelPort,
    ModelCompletion,
    ModelIdentity,
    ModelReadiness,
    ReadinessReport,
    Record,
    ToolSpec,
)


class ModelClient:
    """Explicit transport adapter. Only preflight and complete contact the configured model."""

    def __init__(self, client: Any):
        self._client = client

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity.from_dict(self._client.identity)

    def preflight(self) -> ModelReadiness:
        """Probe the selected endpoint with a minimal capability request."""
        self._client.preflight()
        return ModelReadiness(ready=True, identity=self.identity, reason=None)

    def complete(
        self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice: str | dict | None = None
    ) -> ModelCompletion:
        """Send exactly one request. Transport and validation errors propagate."""
        return ModelCompletion.from_dict(_binding("registry").completion(self._client, messages, tools, tool_choice))


class ComponentRegistry:
    """Installed components and trusted adapters scoped to one Rigo instance."""

    def __init__(self, local: Path | None = None):
        self._local = local

        self._harnesses: dict[str, tuple[HostedHarness, str]] = {}
        self._models: dict[str, ModelPort] = {}

    def register_harness(self, name: str, adapter: HostedHarness, *, version: str) -> None:
        """Register reviewed Python code in this process. Never use this for an untrusted wheel."""
        if (
            not valid_label(name)
            or name in self.harnesses()
            or not valid_label(version)
            or not isinstance(adapter, HostedHarness)
        ):
            raise ContractError("Expected a unique harness name, version and HostedHarness implementation")
        hosted_description(adapter, name, version)
        self._harnesses[name] = (adapter, version)

    def register_model(self, name: str, model: ModelPort) -> None:
        """Register an in-process ModelPort without overriding a configured endpoint."""
        if not valid_label(name) or name in self.models() or not isinstance(model, ModelPort):
            raise ContractError("Expected a unique model profile and ModelPort implementation")
        check_model(model)
        self._models[name] = model

    def tools(self) -> list[ToolSpec]:
        """Return all registered schemas. An episode may offer a smaller set."""
        return [ToolSpec.from_dict(item) for item in _binding("registry").catalog()]

    def harnesses(self) -> list[str]:
        return [*_binding("registry").harnesses(), *self._harnesses]

    def describe_harness(self, kind: str) -> Record:
        if kind in self._harnesses:
            adapter, version = self._harnesses[kind]
            return Record.from_dict({**hosted_description(adapter, kind, version), "kind": kind, "version": version})
        return Record.from_dict(_binding("registry").describe_harness(kind))

    def models(self) -> list[str]:
        return [*_binding("registry").models(self._local), *self._models]

    def model(self, profile: str) -> ModelPort:
        """Bind a named client without sending a request or selecting a fallback."""
        if profile in self._models:
            return self._models[profile]
        return ModelClient(_binding("registry").model(profile, self._local))


class PluginManager:
    """The host reads wheel metadata. Execution is delegated to the isolated worker."""

    def __init__(self, local: Path | None = None):
        self._local = local

    def _catalog(self):
        return _binding("registry").plugins(self._local)

    def inspect(self, wheel: str | Path) -> Record:
        return Record.from_dict(_binding("registry").inspect(wheel))

    def validate(self, wheel: str | Path, *, digest: str | None = None) -> Record:
        """Validate the manifest and optionally pin the entire wheel by SHA-256."""
        info = self.inspect(wheel)
        if digest is not None and info.digest != digest:
            raise ContractError("Plugin digest mismatch")
        return info

    def install(self, wheel: str | Path) -> Record:
        """Store a reviewed wheel without enabling it."""
        return Record.from_dict(self._catalog().install(Path(wheel)))

    def list(self) -> Record:
        return Record.from_dict(self._catalog().inventory())

    def enable(self, plugin_id: str, *, digest: str) -> Record:
        return Record.from_dict(self._catalog().set_enabled(dict(id=plugin_id, digest=digest, enabled=True)))

    def disable(self, plugin_id: str, *, digest: str) -> Record:
        return Record.from_dict(self._catalog().set_enabled(dict(id=plugin_id, digest=digest, enabled=False)))


class StationManager:
    """Observe an existing CAP MCP session under the observe ceiling."""

    async def doctor(self, config: str | Path | dict, *, output: str | Path) -> ReadinessReport:
        """Attach once, collect read-only evidence, check command count and detach."""
        return ReadinessReport.from_dict(await _binding("registry").station(config, output, 1))

    async def observe(self, config: str | Path | dict, *, episodes: int = 2, output: str | Path) -> ReadinessReport:
        """Seal one or two read-only episodes. No Home, reset or control channel."""
        return ReadinessReport.from_dict(await _binding("registry").station(config, output, episodes))
