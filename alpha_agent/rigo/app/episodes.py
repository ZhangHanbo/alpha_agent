"""Own the lifecycle and durable evidence of a configured episode."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import sys
from threading import Event
from time import monotonic
import traceback

from ..contracts.events import EventKind
from ..contracts import CONTRACT_VERSION
from ..contracts.open_task import is_open_tabletop
from ..core.errors import RemoteError
from ..eval import EvaluatorAnnex
from ..recording import EpisodeBundle
from .config import resolve_config
from .evaluation import episode_provenance
from .registry import backend_module, open_registered_worker
from . import session as sessions


def infrastructure_failure(case, error):
    return {
        "contract": CONTRACT_VERSION,
        "case_id": case["id"],
        "status": "infrastructure_error",
        "reason": "backend_unavailable",
        "error": str(error),
        "score": None,
        "history": [],
        "evaluator_annex": EvaluatorAnnex(case).result(status="infrastructure_error"),
    }


@dataclass
class HostedEpisode:
    session: sessions.EpisodeSession
    adapter: object
    bundle: EpisodeBundle
    result: dict | None = None
    complete: bool = False
    seed: int = 0
    operator_stop: Event = field(default_factory=Event, init=False, repr=False, compare=False)

    def stop(self):
        self.operator_stop.set()
        self.bundle.emit(EventKind.OPERATOR_STOP, {}, channel="operator")
        return self.adapter.request_stop()

    def finish(self, reason="policy_stop", *, error=None, complete=True):
        return self.save(self.session.finish(reason, error=error), complete=complete)

    def save(self, result, *, complete=True):
        if self.result is None:
            self.bundle.persist_result(result)
            self.result = result
            self.complete = complete and result["status"] == "completed"
        elif not complete:
            self.complete = False
        return self.result

    def inject_fault(self, fault):
        return self.session.inject_fault(fault)


def _episode_provenance(config, session, adapter):
    value = {**session.provenance, "simulator": adapter.identity}
    if is_open_tabletop(config) and (scene := (adapter.case_identity or {}).get("scene_sha256")) is not None:
        value["realized_scene_sha256"] = scene
    return value


@contextmanager
def hosted_episode(
    config,
    case,
    directory,
    *,
    driver,
    approver=None,
    event_sink=None,
    step_mode=False,
    frame_sink=None,
    trial_scope=None,
):
    """Keep worker, verification, and final evidence under one episode owner."""
    directory = Path(directory).absolute()
    config = resolve_config(config)
    settings = config.get("recording", "video")
    if isinstance(settings, str):
        settings = {"level": settings}
    bundle = EpisodeBundle(
        directory,
        case,
        driver=driver,
        mode=config.get("runtime", {}).get("mode", "bounded_auto"),
        recording=settings.get("level", "video"),
        fps=settings.get("fps", 10),
        provenance={"resolved_config": config, "step_mode": step_mode},
    )
    started = monotonic()
    sim = {"runtime_python": sys.executable, **config.get("simulator", {})}
    episode, terminal, failed = None, None, False

    def emit(kind, payload, **kwargs):
        nonlocal terminal
        if kind == "session.finished":
            terminal = payload, kwargs
            return
        event = bundle.emit(kind, payload, **kwargs)
        if event_sink is not None and event is not None:
            event_sink(event)

    def ask(call, context, verdicts):
        emit(EventKind.APPROVAL_REQUESTED, {"call": call.to_dict(), "verdicts": verdicts}, request_id=call.request_id)
        answer = approver(call, context, verdicts)
        resolution = (
            answer if isinstance(answer, str) else "approval_granted" if answer is True else "approval_declined"
        )
        emit(EventKind.APPROVAL_RESOLVED, {"resolution": resolution}, request_id=call.request_id)
        return answer

    def progress(message):
        emit(EventKind.EXECUTION_PROGRESS, {}, **message)

    try:
        with ExitStack() as stack:
            adapter = stack.enter_context(
                open_registered_worker(
                    backend_module(config),
                    sim,
                    recording=bundle.record_worker_config(),
                    stderr=directory / "worker.stderr.log",
                    frame_sink=frame_sink,
                    progress_sink=progress,
                )
            )
            session = sessions.open_session(
                stack,
                adapter,
                config,
                case,
                trial_scope=trial_scope,
                event_sink=emit,
                event_clock=lambda: adapter.clock,
                agent_sink=bundle.append_agent_record,
                approver=(lambda call, context: ask(call, context, [])) if approver else None,
                step_approver=ask if step_mode and approver else None,
            )
            if settings.get("level", "video") != "off":
                session.policy_trace_root = directory / "agent" / "trace"
            episode = HostedEpisode(session, adapter, bundle, seed=case.get("seed", 0))
            provenance = _episode_provenance(config, session, adapter)
            provenance.update(episode_id=session.episode_id, initialization_s=monotonic() - started)
            witness = episode_provenance(episode)
            if witness["realized_reset_sha256"]:
                provenance.update(witness)
            bundle.update_provenance(provenance)
            yield episode
            if episode.result is None:
                episode.finish("host_eof", complete=False)
    except BaseException as error:
        failed = True
        evidence = {"message": str(error), "traceback": traceback.format_exc()}
        if isinstance(error, RemoteError):
            evidence["remote_traceback"] = error.remote_traceback
        emit(EventKind.INFRA_ERROR, evidence, channel="operator")
        if episode is None:
            bundle.persist_result(infrastructure_failure(case, error))
        else:
            episode.finish("host_error", error=error, complete=False)
        raise
    finally:
        if terminal is not None:
            payload, kwargs = terminal
            event = bundle.emit(EventKind.SESSION_FINISHED, payload, **kwargs)
            if event_sink is not None and event is not None:
                event_sink(event)
        bundle.finalize(complete=episode is not None and episode.complete and not failed)
