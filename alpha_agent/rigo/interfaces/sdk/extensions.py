"""Instance-scoped adapters for explicitly trusted Python objects. No paths or dynamic imports."""

from copy import deepcopy
from types import SimpleNamespace
from time import monotonic, time

from ...app.harnesses import HarnessRun, api_client, harness_config, make_harness_run
from ...core.digest import fingerprint
from ...drivers.chat import ChatResult
from ...runtime.tools.bindings import canonical_profile


def _plain(value):
    return value.to_dict() if hasattr(value, "to_dict") else deepcopy(value)


class _InjectedModel:
    """Adapt public ModelCompletion objects to the host's audited ChatResult contract."""

    def __init__(self, model, expected):
        self._model = model
        self.identity = deepcopy(expected)
        self._verify_identity()
        self.audit = []

    def _verify_identity(self, response=None):
        returned = getattr(response, "identity", None)
        if _plain(self._model.identity) != self.identity or (
            returned is not None and _plain(returned) != self.identity
        ):
            raise ValueError("Injected model identity changed")

    def preflight(self):
        self._verify_identity()
        check = self._model.preflight()
        self._verify_identity(check)
        if check is not None and not check.ready:
            raise ValueError(check.reason or "Model preflight failed")

    def complete(self, messages, *, tools=None, tool_choice=None):
        self._verify_identity()
        start, stamp = monotonic(), time()
        result = self._model.complete(messages, tools=tools, tool_choice=tool_choice)
        self._verify_identity(result)
        model = getattr(result, "model", None) or self.identity.get("model")
        usage = _plain(result.usage)
        self.audit.append(
            dict(
                prompt_sha256=fingerprint(messages),
                model=model,
                started_s=stamp,
                latency_s=monotonic() - start,
                usage=usage,
            )
        )
        return ChatResult(result.text, tuple(_plain(call) for call in result.tool_calls), usage, model)


class Adapters:
    def __init__(self, config, local, registry):
        definition = config.get("harness") or {}
        self.config, self.local = config, local
        self.kind = definition.get("kind")
        self.profile = (config.get("model") or {}).get("profile")
        self.extension = registry._harnesses.get(self.kind)
        self.model = registry._models.get(self.profile)
        self.identity = _plain(self.model.identity) if self.model is not None else None
        self.details = None
        if self.extension is not None:
            self.details = {"vision": False, "tool_calls": False, **_plain(registry.describe_harness(self.kind))}

    def resolve(self):
        if not self.extension:
            return harness_config(self.config)
        if self.config.get("policy") or set(self.config["harness"]) - {"kind", "settings"}:
            raise ValueError("A registered Python harness only accepts kind and settings")
        if not self.config.get("tools") or not self.profile:
            raise ValueError("Select explicit model and tools for a registered harness")
        return {**self.config, "tools": canonical_profile(self.config["tools"])}

    def identify(self, components):
        if self.details is not None:
            entry = components["harness"]
            entry.update(version=self.details["version"], digest=fingerprint([entry, self.details]))
        if self.identity is not None:
            identity = self.identity
            components["model"].update(
                digest=fingerprint([self.profile, identity]),
                revision=identity.get("revision"),
                capabilities=[k for k in ("images", "tool_calls") if identity.get(k)],
            )

    def method(self):
        model = _InjectedModel(self.model, self.identity) if self.model is not None else None
        if not self.extension:
            return make_harness_run(self.config, local=self.local, model=model)
        adapter, version = self.extension
        binding = SimpleNamespace(
            __name__=f"{type(adapter).__module__}.{type(adapter).__qualname__}@{version}",
            describe=lambda: self.details,
            run_episode=adapter.run_episode,
        )
        if callable(getattr(adapter, "prepare", None)):
            binding.prepare = adapter.prepare
        settings = self.config["harness"].get("settings", {})
        tools = self.config["tools"]
        if isinstance(tools, str):
            tools = {"profile": tools}
        return HarnessRun(self.kind, binding, model or api_client(self.profile, self.local), settings, tools)
