"""Bind the external agentic-libero decision loop to Rigo's verified episode ports."""

import json
from time import monotonic
from types import SimpleNamespace

from ...rigo.contracts.harness import EpisodePort, ModelPort, ToolPort
from ...rigo.core.digest import fingerprint
from ...rigo.recording.bundle import has_private_fields
from ._method import observation_message
from .program import ProgramIsolationError, run_program


def _implementation():
    try:
        from cap_harness import hosted
    except ImportError as error:
        raise ValueError("Install agentic-on-liberopro with cap_harness.hosted in the Rigo host environment") from error
    return hosted


def describe():
    return _implementation().describe()


def validate_settings(settings, *, simulation):
    return _implementation().validate_settings(settings, simulation=simulation)


class _Rehearsal:
    """The isolated worker has a validator for a tool pipe, never the live episode."""

    def __init__(self, tools):
        self.tools = tools
        self.steps = []

    def call(self, tool, args, **_):
        self.tools.resolve(tool, args)
        self.steps.append({"tool": tool, "args": args})
        return {}


def _verify(tools, candidate, digest, remaining):
    if remaining <= 0 or fingerprint(candidate) != digest:
        return False
    # All model output is serialized data. Only this constant routine executes.
    payload = json.dumps(candidate, sort_keys=True, separators=(",", ":"), allow_nan=False)
    source = (
        "import json, hashlib\n"
        f"payload = {payload!r}\n"
        "for step in json.loads(payload).get('skill_program', []):\n"
        "    call(step['tool'], step['args'])\n"
        "print(hashlib.sha256(payload.encode()).hexdigest())"
    )
    rehearsal = _Rehearsal(tools)
    result = run_program(rehearsal, tools, source, timeout=min(remaining, 5))
    return result.ok and result.stdout.strip() == digest and rehearsal.steps == candidate.get("skill_program", [])


def preflight(settings):
    rsi = settings["rsi"]
    if rsi["max_revisions_per_episode"] and rsi["activation"] == "sandbox_verified":
        if not _verify(SimpleNamespace(specs=[]), {}, fingerprint({}), 5):
            raise ProgramIsolationError("Agentic-libero revision sandbox failed its read-only rehearsal")


def _encode(public, **options):
    if has_private_fields(public):
        raise ValueError("Private evaluator data in the public harness view")
    return observation_message(public, **options)


def run_episode(episode: EpisodePort, model: ModelPort, tools: ToolPort, *, artifact=None, settings=None):
    if artifact is not None:
        raise ValueError("Episode-local edits cannot be loaded as an agentic_libero artifact")

    def verify(candidate, digest, _remaining):
        before = episode.observe()
        remaining = before["budgets"]["wall_s"]
        started = monotonic()
        try:
            verified = _verify(tools, candidate, digest, remaining)
        except (OSError, ProgramIsolationError):
            return False
        return verified and not episode.finished and monotonic() - started < remaining

    return _implementation().run_episode(
        episode, model, tools, settings=settings or {}, encode_observation=_encode, verify_candidate=verify
    )
