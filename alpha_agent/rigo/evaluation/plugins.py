"""Run a catalog-approved wheel in the existing isolated Rigo worker, through host-owned trial ports."""

from collections.abc import Mapping
from contextlib import nullcontext
from time import monotonic
from types import SimpleNamespace

from alpha_agent_sdk import HarnessSpec

from ..app.plugins import PluginCatalog, PluginDriver
from ..app.plugins.transport import connect
from .model import complete
from .protocol import Halt


class _Inference:
    """The worker has access to the host's metered model only through its inference permission."""

    def __init__(self, model, spec):
        self.model = model
        self.audit = []
        self.profile = SimpleNamespace(images="images" in spec.permissions)

    def complete(self, messages):
        return complete(self.model, messages)

    def cancel_when(self, guard):
        if guard():
            raise TimeoutError("Plugin inference deadline exceeded")
        return nullcontext()


def _program_spec(tools):
    return {
        "name": "run_policy",
        "description": "Propose an executable sequence of declared actions, subject to the episode budget.",
        "parameters": {
            "type": "object",
            "required": ["skill_program"],
            "additionalProperties": False,
            "properties": {
                "mode": {"enum": ["continue", "restart"]},
                "skill_program": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {
                        "type": "object",
                        "required": ["tool", "args"],
                        "additionalProperties": False,
                        "properties": {"tool": {"enum": sorted(tools)}, "args": {"type": "object"}},
                    },
                },
            },
        },
    }


class IsolatedHarness:
    """Opt-in v2 adapter for rigo.plugin/v1. An extension cannot submit arbitrary Python."""

    def __init__(self, name, *, backend, seed, digest, local=None, cancelled=None):
        if not digest:
            raise ValueError("Pin the enabled plugin digest")
        self.catalog = PluginCatalog(local)
        self.package = self.catalog.require(name, digest)
        spec = self.package.spec
        if spec.kind == "task" or backend not in spec.backends or self.catalog.worker is None:
            raise ValueError("The enabled extension requires a compatible configured worker")
        if reason := self.catalog.unavailable(self.package):
            raise ValueError(reason)
        self.seed = seed
        self.cancelled = cancelled or (lambda: False)

    def describe(self):
        return HarnessSpec(
            name=self.package.spec.id,
            version=f"{self.package.version}+{self.package.digest}",
            supports_debugging="run_policy" in self.package.spec.tools,
            revisions_verifiable=False,
        )

    _program_spec = staticmethod(_program_spec)

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        spec, worker = self.package.spec, self.catalog.worker
        if worker is None:
            raise ValueError("A configured worker is required for isolated evaluation")
        permitted = set(spec.tools) - {"run_policy"}
        if "run_policy" in spec.tools and not permitted:
            raise ValueError("Declare at least one tool for an executable proposal")
        if artifact is not None or permitted - {s["name"] for s in tools.specs}:
            raise ValueError("An isolated plugin may only use its declared, available tools")
        options = spec.options(settings or {})
        client = _Inference(model, spec) if "inference" in spec.permissions else None

        def check():
            if self.cancelled():
                raise Halt("cancelled")
            if episode.remaining_budget["wall_s"] <= 0:
                raise Halt("wall_s_budget")
            return False

        def deadline():
            return monotonic() + min(worker.timeout_s, episode.remaining_budget["wall_s"])

        check()
        with connect(
            self.package,
            worker,
            options,
            self.seed,
            check,
            deadline(),
            wall_s=episode.remaining_budget["wall_s"],
        ) as pipe:
            driver = PluginDriver(pipe, self.package, worker, client, deadline, check)
            last = None
            while not episode.finished:
                view = episode.observe()
                view["tools"] = [s for s in tools.specs if s["name"] in permitted]
                if "run_policy" in spec.tools:
                    view["tools"].append(self._program_spec(permitted))
                view["last_receipt"] = last
                proposal = driver.act(view, []).call
                if proposal is None:
                    break
                if isinstance(proposal, Mapping):
                    name, args = proposal["tool"], proposal["args"]
                else:
                    name, args = proposal.tool, proposal.args
                if name == "run_policy":
                    from jsonschema import Draft202012Validator

                    if not Draft202012Validator(self._program_spec(permitted)["parameters"]).is_valid(args):
                        raise ValueError("A plugin sequence must use only declared tools")
                    result = episode.run_policy(
                        {"skill_program": args["skill_program"]}, **({"mode": args["mode"]} if "mode" in args else {})
                    )
                    last = {"status": "ok" if result.get("program_ok") else "failed", "error": result.get("error")}
                else:
                    last = episode.call(name, args, observation_id=view["observation"]["id"])["receipt"]
        episode.finish()
        return {"extension": self.package.identity, "audit": "private_program_changes_unobservable"}


class IsolatedHarnessV3(IsolatedHarness):
    """A pinned plugin may propose declared actions on the current trial. No restart capability."""

    def describe(self):
        from alpha_agent_sdk.contracts.v3 import HarnessSpecV3

        spec = self.package.spec
        settings = {
            key: {"type": field.type, "title": field.label, "default": field.default}
            for key, field in spec.settings.items()
        }
        return HarnessSpecV3(
            spec.id,
            f"{self.package.version}+{self.package.digest}",
            implementation="rigo.plugin/v1",
            label=spec.label,
            supported_environments=tuple("libero-pro" if key == "libero" else key for key in spec.backends),
            settings_schema={"type": "object", "properties": settings, "additionalProperties": False},
            default_settings=spec.options({}),
            requires_images="images" in spec.permissions,
            requires_model="inference" in spec.permissions,
            required_tools=tuple(t for t in spec.tools if t != "run_policy"),
        )

    def bind_trial(self, *, seed):
        if seed is not None:
            self.seed = seed

    @staticmethod
    def _program_spec(tools):
        proposal = _program_spec(tools)
        proposal["description"] = "Propose a sequence of declared actions on the active trial."
        del proposal["parameters"]["properties"]["mode"]
        return proposal

    def run_trial(self, trial, model, tools, *, artifact=None, experience=None, settings=None):
        return super().run_episode(trial, model, tools, artifact=artifact, experience=experience, settings=settings)
