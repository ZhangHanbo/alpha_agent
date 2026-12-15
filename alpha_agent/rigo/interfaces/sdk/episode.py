"""Restrict step-by-step programs to the same public port and durable session."""

from contextlib import contextmanager
from copy import deepcopy
from time import monotonic

from ...app.episodes import hosted_episode
from ...app.harnesses import EpisodePort
from ...core.jsonio import write_new_json
from ...runtime.tools.bindings import ToolBindings


def result_fields(result):
    raw = {k: v for k, v in result.items() if k not in {"history", "evaluator_annex"}}
    raw.setdefault("episode_id", None)
    raw.setdefault("termination_reason", result.get("reason"))
    raw.setdefault("execution_status", result.get("status"))
    raw.setdefault("task_success", None)
    raw.setdefault("calls", 0)
    raw.setdefault("controls", 0)
    verification = raw.get("verification")
    if isinstance(verification, str):
        raw["verification"] = {"verdict": verification}
    raw.setdefault("verification", None)
    return raw


class _Manual:
    def __init__(self, episode, port):
        self._episode = episode
        self._port = port
        self.id = episode.session.episode_id

    @property
    def finished(self):
        return self._port.finished

    @property
    def budgets(self):
        return self._episode.session.budgets

    def observe(self):
        return self._port.observe()

    def call(self, tool, args, **options):
        if not isinstance(options.get("observation_id"), str) or not options["observation_id"]:
            raise ValueError("An observation_id is required")
        if tool in ("observe", "finish"):
            raise ValueError("Use the dedicated observe() or finish() method")
        started = monotonic()
        target, arguments = self._port.bindings.resolve(tool, args)
        view = self._port.call(tool, deepcopy(args), **options)
        receipt = view.pop("receipt")
        request = {
            **self._port.executed_requests[-1],
            "tool": target,
            "args": arguments,
            **{k: v for k, v in options.items() if v is not None},
        }
        return dict(request=request, view=view, receipt=receipt, timing={"elapsed_s": monotonic() - started})

    def finish(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A termination reason is required")
        return result_fields(self._episode.finish(reason))


@contextmanager
def manual(config, case, directory, bindings):
    with hosted_episode(config, case, directory, driver="sdk") as episode:
        session = episode.session
        bound = ToolBindings(session.specs, bindings, profile_digest=session.tool_profile_sha256)
        write_new_json(directory / "tool-bindings.json", bound.evidence)
        episode.bundle.update_provenance({"tool_bindings_sha256": bound.digest})
        yield _Manual(episode, EpisodePort(session, bound))
