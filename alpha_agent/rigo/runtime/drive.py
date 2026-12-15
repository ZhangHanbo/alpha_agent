"""Run scripted, hold, and actor decisions through a single verified session loop."""

from time import monotonic

from ..contracts.events import EventKind
from ..contracts import ToolCall
from ..contracts.driver import DriverStep


class ScriptedDriver:
    request_prefix = "step"
    end_reason = "script_finished"
    records_agent_events = False

    def __init__(self, actions):
        self.actions = actions

    def reset(self, seed):
        self.pending = iter(self.actions)

    def turn_limit(self, budget):
        return len(self.actions)

    def act(self, context, history):
        call = next(self.pending)
        if call == {"finish": True}:
            return DriverStep(None)
        if call.get("proposal_id") == "$last":
            call = {**call, "proposal_id": context["last_receipt"]["proposal"]["proposal_id"]}
        return DriverStep(call)


class HoldDriver(ScriptedDriver):
    end_reason = "policy_stop"

    def __init__(self):
        super().__init__(())


class ActorDriver:
    request_prefix = "local"
    end_reason = "call_budget"
    records_agent_events = True

    def __init__(self, actor):
        self.actor = actor

    def reset(self, seed):
        if hasattr(self.actor, "reset"):
            self.actor.reset(seed)

    def turn_limit(self, budget):
        return budget

    def act(self, context, history):
        act = self.actor.act if hasattr(self.actor, "act") else self.actor
        if not hasattr(self.actor, "prompt"):
            # Legacy teachers inspect execution fields on the receipt itself.
            history = [{**turn, "receipt": {**turn["receipt"], **turn["receipt"]["execution"]}} for turn in history]
        value = act(context["observation"], context["tools"], history)
        call, sample = value if isinstance(value, tuple) else (value, None)
        return DriverStep(call, escalate=call == {"escalate": True}, sample=sample)


def actor_context(context):
    """Project stable task context for model prompts and teacher demonstrations."""
    observation = {
        **context["observation"],
        "rigo_context": {key: context[key] for key in ("contract", "mode", "state", "embodiment", "belief")},
    }
    observation["rigo_context"]["budgets"] = {key: context["budgets"][key] for key in ("calls", "controls", "risk")}
    return {**context, "observation": observation}


def _actor_receipt(session, step, request_id, elapsed):
    call = step.call.to_dict() if isinstance(step.call, ToolCall) else step.call
    actual_request = call.get("request_id", call.get("id", request_id)) if isinstance(call, dict) else request_id
    if save_sample := getattr(session, "record_sample", None):
        save_sample(actual_request, step.sample, elapsed)
    if event := getattr(session, "event", None):
        response = {"call": call, "latency_s": elapsed}
        if isinstance(step.sample, dict):
            response.update({key: step.sample[key] for key in ("response", "thinking") if key in step.sample})
        event(EventKind.AGENT_RESPONDED, response, request_id=actual_request)


def _actor_call(call, request_id, observation_id):
    if isinstance(call, ToolCall):
        return call
    request = None
    if isinstance(call, dict):
        call = dict(call)
        request = {"request_id": call.pop("id", request_id), "observation_id": observation_id, **call}
    try:
        return ToolCall.from_dict(request)
    except (TypeError, ValueError, KeyError):
        return {"request_id": request_id, "observation_id": observation_id, "tool": "invalid_model_call", "args": {}}


def _decision(driver, context, history, request_id, ordinal):
    # Remote inference also binds its response to the host request and turn number.
    if act_turn := getattr(driver, "act_turn", None):
        return act_turn(context, history, request_id=request_id, ordinal=ordinal)
    return driver.act(context, history)


def run_driver(session, driver, *, seed, before_call=None, before_dispatch=None, on_ready=None):
    """Keep policy input, request IDs, and verified dispatch aligned."""
    driver.reset(seed)
    if on_ready is not None:
        on_ready()
    records = getattr(driver, "records_agent_events", True)
    prefix = getattr(driver, "request_prefix", "local")
    event = getattr(session, "event", None) if records else None
    limit = session.budgets["calls"]
    if turn_limit := getattr(driver, "turn_limit", None):
        limit = turn_limit(limit)
    for ordinal in range(limit):
        if session.finished:
            break
        if before_call is not None and not before_call():
            return session.finish("operator_stop")
        context = session.context()
        request_id = f"{prefix}-{ordinal}"
        if records:
            context = actor_context(context)
        observation = context["observation"]
        if event:
            event(EventKind.AGENT_REQUESTED, {"observation_id": observation["id"]}, request_id=request_id)
        started = monotonic()
        step = _decision(driver, context, session.history, request_id, ordinal)
        if before_dispatch is not None and before_dispatch() is False:
            return session.finish("operator_stop")
        if session.finished or session.budgets["wall_s"] <= 0:
            return session.finish("wall_budget")
        if session.observation["id"] != observation["id"]:
            raise RuntimeError("Driver decision referred to a stale observation")
        if records:
            _actor_receipt(session, step, request_id, monotonic() - started)
            if step.call is None or step.escalate:
                return session.finish(
                    "escalated" if step.escalate else "policy_stop", sample=step.sample, policy_observation=observation
                )
            request = _actor_call(step.call, request_id, observation["id"])
            session.dispatch(request, sample=step.sample, policy_observation=observation)
        elif isinstance(step.call, ToolCall):
            session.dispatch(step.call)
        elif step.call is not None:
            session.dispatch({"request_id": request_id, "observation_id": observation["id"], **step.call})
        else:
            break
    return session.finish(getattr(driver, "end_reason", "call_budget"))
