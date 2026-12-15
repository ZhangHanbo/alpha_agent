"""Qualify the stock BEHAVIOR websocket evaluator with a verified Rigo episode."""

from dataclasses import asdict
from pathlib import Path

from ..backends.behavior import BEHAVIOR_STOCK_RUNNER, finish_stock_evaluation, open_stock_evaluation
from ..contracts.events import EventKind
from ..core.errors import ControlAbort
from ..eval import EvaluatorAnnex
from ..recording import EpisodeBundle
from ..runtime.drive import ActorDriver, run_driver
from ..runtime.session import EpisodeSession
from ..runtime.session.options import SessionHooks, SessionServices
from .episodes import infrastructure_failure


def evaluate_stock(config, case, policy, *, output, profile, limits, segmenter=None, cancelled=None):
    """Run an explicit candidate case and seal it only after the official evaluator exits."""
    if "development_max_steps" in config and case.get("partition") != "development":
        raise ValueError("A shortened stock BEHAVIOR horizon requires a declared development case")
    if case.get("faults"):
        raise ValueError("The stock BEHAVIOR evaluator cannot inject Rigo faults")
    output = Path(output).expanduser().resolve()
    bundle = EpisodeBundle(
        output,
        case,
        driver=BEHAVIOR_STOCK_RUNNER,
        mode="bounded_auto",
        recording="turns",
        provenance={"limits": asdict(limits)},
    )
    annex = EvaluatorAnnex(case)
    result = None

    def emit(kind, payload, **kwargs):
        if kind != EventKind.SESSION_FINISHED:
            bundle.emit(kind, payload, **kwargs)

    try:
        with open_stock_evaluation(config, case, output / "native", cancelled=cancelled) as adapter:
            session = EpisodeSession(
                adapter,
                case,
                tools=profile,
                limits=limits,
                hooks=SessionHooks(event_sink=emit, agent_sink=bundle.append_agent_record),
                services=SessionServices(segmenter=segmenter, annex=annex),
            )
            bundle.update_provenance({**session.provenance, "simulator": adapter.identity})
            result = run_driver(
                session,
                ActorDriver(policy),
                seed=case.get("seed", 0),
                before_call=(lambda: not cancelled()) if cancelled is not None else None,
            )
            if result["status"] != "completed":
                raise RuntimeError(result["error"])
            if result["reason"] in {"operator_stop", "escalated"}:
                raise ControlAbort(result["reason"])
            native = finish_stock_evaluation(adapter, case, output / "native")
        cost = result["evaluator_annex"]["cost"]
        result = {**result, **native, "evaluator_annex": annex.result(native["score"], cost=cost)}
    except Exception as error:
        failure = infrastructure_failure(case, error)
        if result is not None:
            failure["reason"] = "native_evaluation_failed"
            failure["history"] = result["history"]
            failure["evaluator_annex"] = annex.result(
                status="infrastructure_error", cost=result["evaluator_annex"]["cost"]
            )
        if isinstance(error, ControlAbort):
            failure["reason"] = str(error)
            bundle.emit(EventKind.OPERATOR_STOP, {"reason": str(error)}, channel="operator")
        else:
            bundle.emit(EventKind.INFRA_ERROR, {"message": str(error)}, channel="operator")
        result = failure
        raise
    finally:
        if result is not None:
            bundle.emit(
                EventKind.SESSION_FINISHED,
                {key: result[key] for key in ("status", "reason", "calls", "controls") if key in result},
            )
        bundle.finalize(result, complete=bool(result and result["status"] == "completed"))
    return result
