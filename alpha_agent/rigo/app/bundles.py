"""Application operations on stored Rigo episode bundles."""

from ..contracts.open_task import is_open_tabletop
from ..core.jsonio import read_json, write_new_json
from ..recording import (
    compare_replay,
    export_html,
    finish_run,
    inspect_bundle,
    read_events,
    read_trace,
    start_run,
    validate_bundle,
)
from .episodes import hosted_episode

__all__ = [
    "export_html",
    "finish_run",
    "inspect_bundle",
    "read_json",
    "resimulate",
    "start_run",
    "validate_bundle",
    "write_new_json",
]


def resimulate(bundle, *, record="full", output=None):
    """Replay stored calls, approvals and faults on the recorded reset."""
    description = read_json(bundle / "manifest.json")
    config = {**description["provenance"]["resolved_config"], "recording": record}
    case = description["case"]
    output = output or bundle.with_name(bundle.name + "-resimulated")
    original = read_trace(bundle)
    turns = {turn["call"]["request_id"]: turn for turn in original if turn.get("call") is not None}
    events = read_events(bundle, incomplete=not description["complete"])

    def approval(call, _context, _verdicts):
        reason = next(
            (
                verdict.get("reason")
                for verdict in turns[call.request_id]["receipt"]["verdicts"]
                if verdict["layer"] == "approval"
            ),
            None,
        )
        if reason in {"approval_timeout", "approval_superseded", "operator_stop"}:
            return reason
        return reason == "approval_granted"

    with hosted_episode(
        config,
        case,
        output,
        driver="resimulate",
        approver=approval,
        step_mode=description["provenance"].get("step_mode", False),
    ) as episode:
        if is_open_tabletop(config):
            expected = description["provenance"].get("realized_scene_sha256")
            realized = episode.adapter.case_identity.get("scene_sha256")
            if expected is not None and expected != realized:
                raise ValueError("The Open Tabletop reset does not match the recorded scene")
        processed = set()
        for event in events:
            kind, request_id = event["kind"], event["request_id"]
            if kind == "fault.scheduled":
                episode.inject_fault(event["payload"])
            elif kind == "call.received" and request_id in turns and request_id not in processed:
                episode.session.dispatch(turns[request_id]["call"])
                processed.add(request_id)
        replay = episode.finish("resimulate_finished")
    return {"output": str(output), **compare_replay(original, replay["history"])}
