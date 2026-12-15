"""Resolve adapter-specific tool contracts and cache their argument validators."""

from jsonschema import Draft202012Validator

from ...contracts import ActionEnvelope, EffectClass, ToolSpec
from .definitions import ResolvedTools


def tool_specs(resolved, max_controls, overrides=None):
    """Keep the established argument grammar while recording physical semantics."""
    overrides = overrides or {}
    return {
        tool.name: ToolSpec(
            name=tool.name,
            version=tool.version,
            description=tool.description,
            parameters=overrides.get(tool.name, {}).get("parameters", tool.parameters),
            returns={"type": "object"},
            group=tool.group,
            effect=tool.effect,
            provider=tool.provider,
            requires=frozenset({tool.provider}) if tool.provider else frozenset(),
            postconditions=overrides.get(tool.name, {}).get("postconditions", tool.postconditions),
            envelope=ActionEnvelope(max_controls=max_controls) if tool.effect != EffectClass.NONE else ActionEnvelope(),
            recovery="hold" if tool.effect != EffectClass.NONE else None,
        )
        for tool in resolved.tools
    }


class ResolvedToolSet:
    """Bind effective schemas and executable tool properties for an episode."""

    def __init__(self, resolved: ResolvedTools, max_controls: int, overrides=None):
        self.specs = tool_specs(resolved, max_controls, overrides)
        self.definitions = {tool.name: tool for tool in resolved.tools}
        self._validators = {}

    def definition(self, name):
        return self.definitions.get(name)

    def validate(self, name, args):
        validator = self._validators.get(name)
        if validator is None:
            schema = self.specs[name].parameters
            Draft202012Validator.check_schema(schema)
            validator = self._validators[name] = Draft202012Validator(schema)
        return validator.is_valid(args)
