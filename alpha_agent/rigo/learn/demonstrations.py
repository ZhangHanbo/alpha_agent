"""Replay successful cases and export contract-compatible supervised data."""

import numpy as np

from ..contracts import CONTRACT_VERSION
from ..core.jsonio import compact_json
from ..runtime.drive import actor_context
from .dataset import write_demonstration


_PLANNER_TOOLS = frozenset({"plan_task", "plan_motion"})


def _outcomes(turns):
    return [
        (
            row["receipt"]["status"],
            row["receipt"].get("reason"),
            row["receipt"]["execution"]["controls"],
            row["receipt"]["observation_id"],
            row["receipt"]["verification"],
            _planner_evidence(row),
        )
        for row in turns
        if row["call"] is not None
    ]


def _planner_evidence(turn):
    if turn["call"]["tool"] in _PLANNER_TOOLS:
        return compact_json(turn["receipt"]["execution"].get("evidence", {}))
    return None


def _same_views(original, replay):
    left = [row for row in original if row["call"] is not None]
    right = [row for row in replay if row["call"] is not None]
    if len(left) != len(right):
        return False
    for expected, actual in zip(left, right, strict=True):
        if expected.get("tools") != actual.get("tools"):
            return False
        before, after = expected.get("observation", {}), actual.get("observation", {})
        if "rigo_context" in before and compact_json(before["rigo_context"]) != compact_json(after.get("rigo_context")):
            return False
        cameras, replayed = before.get("cameras", {}), after.get("cameras", {})
        if before.get("id") != after.get("id") or list(cameras) != list(replayed):
            return False
        for name, source in cameras.items():
            target = replayed[name]
            if source.get("frame") != target.get("frame") or not np.array_equal(source["rgb"], target["rgb"]):
                return False
    return True


def replay_turn_matches(expected, actual, *, compare_outcome=True):
    """Match the parent action and its public input before continuing a branch."""
    return (
        expected["call"] == actual["call"]
        and _same_views([expected], [actual])
        and (not compare_outcome or _outcomes([expected]) == _outcomes([actual]))
    )


def replay_recorded_call(session, turn):
    if turn.get("observation", {}).get("rigo_context", {}).get("contract") == CONTRACT_VERSION:
        observation = actor_context(session.context())["observation"]
        return session.dispatch(turn["call"], policy_observation=observation)
    return session.dispatch(turn["call"])


def _faults(result):
    annex = result.get("evaluator_annex", {})
    return (
        annex.get("fault_schedule_sha256"),
        annex.get("initial_faults", ()),
        [
            (turn["request_id"], turn["injected_faults"])
            for turn in annex.get("turns", ())
            if turn.get("injected_faults")
        ],
    )


def replay_success(session, original):
    """Check that the same call series still succeeds from a fresh native reset."""
    if original["status"] != "completed" or original["score"]["success"] is not True:
        return False
    for row in original["history"]:
        if row["call"] is not None:
            replay_recorded_call(session, row)
    replay = session.finish("demonstration_replay")
    return (
        replay["status"] == "completed"
        and replay["score"]["success"] is True
        and all(replay["score"].get(key) == original["score"].get(key) for key in ("terminated", "truncated"))
        and replay.get("controls") == original.get("controls")
        and replay["tool_profile_sha256"] == original["tool_profile_sha256"]
        and _outcomes(replay["history"]) == _outcomes(original["history"])
        and _same_views(original["history"], replay["history"])
        and _faults(original) == _faults(replay)
    )


def replay_student_skills(session, original):
    """Replay teacher's physical skills and regenerate a view with the student's tools."""
    if "plan_task" in session.specs:
        return None
    executed = 0
    for turn in original["history"]:
        call = turn["call"]
        if call is None:
            continue
        if call["tool"] in _PLANNER_TOOLS and call["tool"] not in session.specs:
            if turn["receipt"]["execution"]["controls"] != 0:
                return None
            continue
        if call["tool"] not in session.specs or session.finished:
            return None
        context = session.context()
        action = {**call, "observation_id": context["observation"]["id"]}
        receipt = session.dispatch(action, policy_observation=actor_context(context)["observation"])
        expected = turn["receipt"]
        if any(receipt.get(field) != expected.get(field) for field in ("status", "reason", "verification")):
            return None
        if receipt["execution"]["controls"] != expected["execution"]["controls"]:
            return None
        executed += 1
    result = session.finish(
        "policy_stop", sample={}, policy_observation=actor_context(session.context())["observation"]
    )
    if (
        not executed
        or result["status"] != "completed"
        or result["score"].get("success") is not True
        or any(result["score"].get(key) != original["score"].get(key) for key in ("scored", "terminated", "truncated"))
        or result["controls"] != original["controls"]
    ):
        return None
    # Replay load affects elapsed time without changing the replayed decisions.
    for turn in result["history"]:
        receipt = turn.get("receipt")
        if receipt is None:
            continue
        turn["receipt"] = {
            **receipt,
            "budgets": {name: value for name, value in receipt["budgets"].items() if name != "wall_s"},
            "execution": {name: value for name, value in receipt["execution"].items() if name != "duration_s"},
        }
    return result


def export_demonstration(path, case_id, result, *, explicit_targets=True, context_turns=0):
    """Write policy-visible turns and the actions the demonstrator actually recorded."""
    if explicit_targets:
        return write_demonstration(path, case_id, result["history"], context_turns=context_turns)

    # Compatibility for prior research exports with explicitly requested derived labels.
    turns = []
    annotations = {turn["request_id"]: turn for turn in result["evaluator_annex"]["turns"]}
    next_decision = None
    for original in result["history"]:
        turn = dict(original)
        call = None if original["call"] is None else dict(original["call"])
        if call is None:
            turns.append(turn)
            continue
        intent = call.get("intent")
        annotation = annotations[call["request_id"]]
        # A privileged label for the next decision does not relabel the action
        # actually taken. Keep only decisions supported by the demonstration.
        if intent is None:
            observed_decision = annotation["decision"]["value"]
            if observed_decision == next_decision or next_decision is None:
                if observed_decision is not None:
                    call["intent"] = {"decision": observed_decision}
        turn["call"] = call
        turns.append(turn)
        label = annotation.get("next_decision")
        next_decision = label.get("value") if isinstance(label, dict) else None
    return write_demonstration(path, case_id, turns)
