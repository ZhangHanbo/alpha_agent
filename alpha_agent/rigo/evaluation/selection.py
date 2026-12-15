"""Bind exactly the authorized names to a trial's existing metered worker."""

from copy import deepcopy

from alpha_agent_sdk import ToolAction, ToolContext, ToolSpec
from jsonschema import Draft202012Validator

from ..core.digest import fingerprint
from .protocol import public


def describe(plugin):
    return ToolSpec.from_dict(plugin.describe()).to_dict()


def primitives(names, plugins):
    return list(
        dict.fromkeys(
            capability
            for name in names
            for capability in (describe(plugins[name]).get("requires", []) if name in plugins else [name])
        )
    )


def _receipt(status, obs_id, reason=None, evidence=None):
    return {
        "status": status,
        "reason": reason,
        "observation_id": obs_id,
        "evidence": evidence or {},
        "execution": {"controls": 0, "stop": "no_control"},
        "claims": [],
        "verification": {"verdict": "inconclusive", "checks": []},
    }


class SelectedTools:
    """A ToolPort snapshot. Wrappers return one declarative action or read-only evidence."""

    def __init__(self, names, base, plugins, *, aliases=None, factory=None):
        self._factory = factory
        self._plugins = dict(plugins)
        self._aliases = dict(aliases or {})
        available = {s["name"]: s for s in base.specs}
        self._source = deepcopy(available)
        self._schemas = {}
        for name in names:
            if name in self._schemas:
                raise ValueError(f"Duplicate tool: {name}")
            if name in plugins:
                spec = describe(plugins[name])
                if spec["name"] != name:
                    raise ValueError("Tool identity changed")
                for capability in spec.get("requires", []):
                    self._target(capability)
            else:
                spec = {**available[self._target(name)], "name": name}
            Draft202012Validator.check_schema(spec["parameters"])
            self._schemas[name] = deepcopy(spec)
        self.digest = fingerprint([base.digest, self._aliases, self.specs])
        self.descriptors = deepcopy(self._schemas)
        self.program_format = getattr(base, "program_format", "ctx")
        self.environment = getattr(base, "environment", None)

    def for_trial(self):
        # Never carry hidden plugin memory from debugging or a prior test across a reset.
        from copy import copy

        trial = copy(self)
        if self._factory:
            trial._plugins = {name: self._factory(name) for name in self._plugins}
            for name, plugin in trial._plugins.items():
                if type(plugin) is not type(self._plugins[name]) or describe(plugin) != self._schemas[name]:
                    raise ValueError(f"Tool identity changed at reset: {name}")
        else:
            trial._plugins = deepcopy(self._plugins)
        return trial

    def _target(self, name):
        target = self._aliases.get(name, name)
        if target not in self._source:
            raise ValueError(f"Unavailable tool or capability: {name}")
        return target

    @property
    def specs(self):
        return deepcopy(list(self._schemas.values()))

    def resolve(self, name, args):
        if not isinstance(name, str) or name not in self._schemas:
            raise ValueError(f"Tool not selected: {name}")
        if not Draft202012Validator(self._schemas[name]["parameters"]).is_valid(args):
            raise ValueError(f"Invalid tool arguments: {name}")
        return name, args

    def dispatch(self, worker, name, args, observation_id, budget, kwargs):
        try:
            self.resolve(name, args)
        except ValueError as error:
            return _receipt("rejected", observation_id, str(error))
        if name not in self._plugins:
            return worker.call(self._target(name), args, observation_id=observation_id, **kwargs)
        view = public(worker.observe())
        observation = view["observation"]
        if observation_id != observation.get("id"):
            return _receipt("rejected", observation_id, "stale_observation")
        schema = self._schemas[name]
        ctx = ToolContext(deepcopy(observation), observation_id, dict(budget), tuple(schema.get("requires", ())))
        try:
            plugin = self._plugins[name]
            if describe(plugin) != schema:
                raise ValueError("Tool description changed")
            result = plugin.execute(ctx, deepcopy(args))
            if schema["effect"] == "read":
                if not isinstance(result, dict) or not Draft202012Validator(schema.get("returns", {})).is_valid(result):
                    raise ValueError("Invalid tool evidence")
                fingerprint(result)
                return _receipt("ok", observation_id, evidence=public(result))
            if not isinstance(result, ToolAction) or result.capability not in ctx.capabilities:
                return _receipt("rejected", observation_id, "undeclared_action")
            target = self._target(result.capability)
            if not Draft202012Validator(self._source[target]["parameters"]).is_valid(result.arguments):
                return _receipt("rejected", observation_id, "invalid_primitive_arguments")
        except Exception as error:
            return _receipt("error", observation_id, f"plugin_error:{type(error).__name__}")
        # A lost worker response must propagate. Never retry an uncertain action here.
        return worker.call(target, result.arguments, observation_id=observation_id, **kwargs)
