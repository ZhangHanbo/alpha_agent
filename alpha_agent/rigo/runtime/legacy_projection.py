"""Project verified relay oracle runs onto the original demonstration format."""

from .drive import ActorDriver, run_driver
from .session import EpisodeSession


RELAY_PROFILE_SHA256 = "0c1e86651e63c966448fd514ff882a0e2bfc614ff489c606982ef89f2c377574"


def _observation(value):
    return {name: value[name] for name in ("id", "instruction", "proprio", "cameras", "stale") if name in value}


def _turn(value, tools):
    receipt, call = value["receipt"], value["call"]
    execution = receipt["execution"]
    projected = {
        "status": str(receipt["status"]) if call is not None else "stopped",
        "controls": execution["controls"],
    }
    if call is not None:
        if receipt.get("reason") is not None:
            projected["reason"] = receipt["reason"]
        if execution.get("evidence"):
            projected["evidence"] = execution["evidence"]
        call = {"id": call["request_id"], "tool": call["tool"], "args": call["args"]}
    projected["observation_id"] = receipt["observation_id"]
    entry = {"observation": _observation(value["observation"]), "tools": tools, "call": call, "receipt": projected}
    if "sample" in value:
        entry["sample"] = value["sample"]
    return entry


def run_verified_relay(adapter, case, policy, *, profile, seed, **limits):
    """Use verified dispatch for the legacy relay oracle with its original wire projection."""
    session = EpisodeSession(adapter, case, tools=profile, **limits)
    tools = profile.schemas
    act = policy.act if hasattr(policy, "act") else policy

    class ProjectedPolicy:
        def reset(self, seed):
            if hasattr(policy, "reset"):
                policy.reset(seed)

        def act(self, observation, _tools, history):
            return act(_observation(observation), tools, [_turn(turn, tools) for turn in history])

    result = run_driver(session, ActorDriver(ProjectedPolicy()), seed=seed)
    projected = {key: result[key] for key in ("case_id", "status", "score", "reason", "controls", "calls", "elapsed_s")}
    if "error" in result:
        projected["error"] = result["error"]
    projected["tool_profile_sha256"] = profile.digest
    projected["history"] = [_turn(turn, tools) for turn in result["history"]]
    return projected
