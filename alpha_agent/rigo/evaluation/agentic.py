"""Agentic Libero v2. A validated RSI draft remains distinct from an executable revision."""

from functools import partial

from jsonschema import Draft202012Validator

from ...integrations.harnesses import agentic_libero
from .model import complete, context, public_feedback, public_prompt, uses_cap


class _Bindings:
    def __init__(self, tools):
        self.tools = tools
        self.program_format = "cap" if uses_cap(tools) else "ctx"
        self.specs = tools.specs
        self.validators = {s["name"]: Draft202012Validator(s["parameters"]) for s in tools.specs}

    def resolve(self, name, args):
        if not isinstance(name, str) or name not in self.validators or not self.validators[name].is_valid(args):
            raise ValueError("Unknown tool or malformed arguments")
        if hasattr(self.tools, "resolve"):
            return self.tools.resolve(name, args)
        return name, args


class _SequenceBindings:
    """Use the CAP reference validator for drafts, then validate resolved values at dispatch."""

    def __init__(self, tools):
        self.tools, self.specs = tools, tools.specs

    def resolve(self, name, args):
        if name not in self.tools.validators or not isinstance(args, dict):
            raise ValueError("Unknown sequence tool or invalid arguments")
        return name, args

    def validate(self, steps):
        from cap_harness.experience.sequence import validate_sequence

        cap = self.tools.tools
        validate_sequence(
            [{"name": step["tool"], "arguments": step["args"]} for step in steps],
            [cap.environment],
            cap.descriptors,
            reusable=True,
        )


def _verify(tools, candidate, digest, remaining):
    from ...integrations.harnesses.program import ProgramIsolationError

    if isinstance(tools, _SequenceBindings) and "skill_program" in candidate:
        tools.validate(candidate["skill_program"])
    try:
        return agentic_libero.verify_candidate(tools, candidate, digest, remaining)
    except (OSError, ProgramIsolationError):
        return False


def run_agentic(episode, model, tools, experience, settings):
    """Adapt host-only validation, public prompts and model transport to CAP's online method."""
    try:
        from cap_harness.hosted import v2
    except ImportError as error:
        raise ValueError("Install agentic-on-liberopro with cap_harness.hosted.v2 in the Rigo host") from error

    tools = _Bindings(tools)
    draft_bindings = _SequenceBindings(tools) if uses_cap(tools) and hasattr(tools.tools, "descriptors") else tools
    return v2.run_episode(
        episode,
        model,
        tools,
        settings=settings,
        draft_bindings=draft_bindings,
        encode_observation=partial(public_prompt, cap=uses_cap(tools)),
        verify_candidate=partial(_verify, draft_bindings),
        complete=complete,
        public_feedback=public_feedback,
        experience_context=context(experience),
    )
