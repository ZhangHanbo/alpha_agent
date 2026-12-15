"""Run one closed-loop policy episode and retain the actual turns."""

from __future__ import annotations

from .legacy_session import EpisodeSession


def run_episode(
    adapter,
    case,
    policy,
    *,
    profile="manipulation",
    max_controls=1600,
    max_calls=64,
    max_controls_per_call=400,
    segmenter=None,
    seed=0,
    safety=None,
):
    session = EpisodeSession(
        adapter,
        case,
        profile=profile,
        max_controls=max_controls,
        max_calls=max_calls,
        max_controls_per_call=max_controls_per_call,
        segmenter=segmenter,
        safety=safety,
    )
    if hasattr(policy, "reset"):
        policy.reset(seed)
    act = policy.act if hasattr(policy, "act") else policy
    for _ in range(max_calls):
        if session.finished:
            break
        output = act(session.observation, session.tools, session.history)
        call, sample = output if isinstance(output, tuple) else (output, None)
        if call is None:
            return session.finish(sample=sample)
        session.dispatch(call, sample=sample)
    return session.finish("call_budget")


def replay_demonstration(adapter, case, original, *, runner=run_episode, **options):
    """Reissue the recorded policy calls from the same reset."""
    if original.get("status") == "infrastructure_error":
        return {"verified": False, "calls": 0, "controls": 0, "success": False, "reason": original["reason"]}
    turns = original["history"]

    def replay(observation, tools, history):
        return turns[len(history)]["call"] if len(history) < len(turns) else None

    result = runner(adapter, case, replay, **options)

    def outcomes(history):
        return [
            tuple(turn["receipt"].get(key) for key in ("status", "reason", "controls", "observation_id"))
            for turn in history
        ]

    return {
        "verified": (
            result["status"] == "completed"
            and result["score"]["success"]
            and result["controls"] == original["controls"]
            and result["tool_profile_sha256"] == original["tool_profile_sha256"]
            and outcomes(result["history"]) == outcomes(turns)
        ),
        "calls": result["calls"],
        "controls": result["controls"],
        "success": result["score"]["success"],
        "reason": result["reason"],
    }
