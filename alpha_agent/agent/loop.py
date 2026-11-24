"""Run one closed-loop policy episode and retain the actual turns."""

from __future__ import annotations

import time

from .tools import Dispatcher


def _score(adapter):
    score = adapter.score()
    if any(type(score.get(key)) is not bool for key in ("success", "terminated", "truncated")):
        raise RuntimeError("Adapter must report Boolean success, terminated and truncated")
    return score


def run_episode(
    adapter, case, policy, *, profile="manipulation", max_controls=1600, max_calls=64,
    max_controls_per_call=400, segmenter=None, seed=0,
):
    if max_calls < 1:
        raise ValueError("The call budget must be positive")
    dispatcher = Dispatcher(
        adapter, profile, max_controls=max_controls, max_controls_per_call=max_controls_per_call, segmenter=segmenter,
    )
    if "segment" in dispatcher.allowed and segmenter is None:
        raise ValueError("Resolved profile exposes segment but SAM3 was not started")
    observation = dispatcher.reset(case)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    act = policy.act if hasattr(policy, "act") else policy
    history = []
    score = _score(adapter)
    reason = "call_budget"
    start = time.monotonic()
    for _ in range(max_calls):
        if score["terminated"] or score["truncated"] or dispatcher.controls >= max_controls:
            reason = "native_boundary"
            break
        output = act(observation, dispatcher.tools, history)
        call, sample = output if isinstance(output, tuple) else (output, None)
        if call is None:
            if sample is not None:
                history.append({
                    "observation": observation, "tools": dispatcher.tools, "call": None, "sample": sample,
                    "receipt": {"status": "stopped", "controls": 0, "observation_id": observation["id"]},
                })
            reason = "policy_stop"
            break
        receipt = dispatcher.dispatch(call)
        turn = {"observation": observation, "tools": dispatcher.tools, "call": call, "receipt": receipt}
        if sample is not None:
            turn["sample"] = sample
        history.append(turn)
        observation = dispatcher.observation
        score = _score(adapter)
    if score["terminated"] or score["truncated"] or dispatcher.controls >= max_controls:
        reason = "native_boundary"
    return {
        "case_id": case["id"], "status": "completed", "score": score, "reason": reason,
        "controls": dispatcher.controls, "calls": len(history), "tool_profile_sha256": dispatcher.resolved.digest,
        "elapsed_s": time.monotonic() - start, "history": history,
    }



def replay_demonstration(adapter, case, original, **options):
    """Reissue the recorded policy calls from the same reset."""
    turns = original["history"]

    def replay(observation, tools, history):
        return turns[len(history)]["call"] if len(history) < len(turns) else None

    result = run_episode(adapter, case, replay, **options)

    def outcomes(history):
        return [
            tuple(turn["receipt"].get(key) for key in ("status", "reason", "controls", "observation_id"))
            for turn in history
        ]

    return {
        "verified": (
            result["score"]["success"] and result["controls"] == original["controls"]
            and result["tool_profile_sha256"] == original["tool_profile_sha256"]
            and outcomes(result["history"]) == outcomes(turns)
        ),
        "calls": result["calls"], "controls": result["controls"], "success": result["score"]["success"],
        "reason": result["reason"],
    }
