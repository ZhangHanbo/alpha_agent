"""RPent API planner contract on Rigo's simulation ports.

This research adapter reuses RPent's Rigo tool envelope, planning prompt and
advisory finish schema. It does not run RPent's native scheduler, memory,
dashboard or robot toolkit. Only the evaluator may publish a task score.
"""

from copy import deepcopy
import json

from alpha_agent_sdk import HarnessSpec
from jsonschema import Draft202012Validator

from ...integrations import rpent
from ...integrations.harnesses import authoring
from ..contracts import TOOL_CALL_SCHEMA
from .model import complete, context, public_prompt, uses_cap


def _functions(tools):
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    declarations = {
        "observe": ("Inspect the current public view.", empty),
        "finish": ("End the task with an advisory status and summary.", rpent.FINISH_SCHEMA),
    }
    for spec in tools.specs:
        name = spec["name"]
        if name in declarations:
            raise ValueError("Duplicate or reserved RPent tool name")
        # The same request and observation envelope as RigoBridge.tool_specs().
        schema = deepcopy(TOOL_CALL_SCHEMA)
        schema["required"].remove("tool")
        del schema["properties"]["tool"]
        if uses_cap(tools):
            for key in ("phase", "proposal_id", "intent"):
                del schema["properties"][key]
        schema["properties"]["args"] = deepcopy(spec["parameters"])
        declarations[name] = spec["description"], schema
    return [
        {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}
        for name, (description, schema) in declarations.items()
    ]


class RPent:
    """A serialized, single-action RPent-style API loop for Studio and native simulation."""

    spec = HarnessSpec("rpent", "2.0", supports_recovery=True)
    requires_artifact = False
    requires_images = False

    def describe(self):
        return self.spec

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        if episode.simulation is not True or artifact is not None:
            raise ValueError("RPent v2 requires live decisions in simulation, without a frozen artifact")
        options = settings or {}
        turns = authoring.positive_count(options, "max_turns", 32, 256)
        cap = uses_cap(tools)
        functions = _functions(tools)
        validators = {
            item["function"]["name"]: Draft202012Validator(item["function"]["parameters"]) for item in functions
        }
        prompt = rpent.SYSTEM_PROMPT
        if cap:
            prompt = prompt.replace("For contact actions declare the expected effect in intent. ", "")
        prompt += " Use exactly one function per turn. Use the latest observation after a failed action."
        prompt += context(experience)
        outcome = {"adapter": "rpent.rigo-api/v2", "native_planner": False, "stop_reason": "decision_budget_exhausted"}
        sent = set()
        recent = []
        for _ in range(turns):
            if episode.finished:
                outcome["stop_reason"] = "episode_finished"
                break
            view = episode.observe()
            if recent:
                view["working_state"] = {"recent_calls": recent[-8:]}
            messages = [
                {"role": "system", "content": prompt},
                public_prompt(view, cap=cap, vision=options.get("vision", True)),
            ]
            calls = complete(model, messages, tools=functions).tool_calls
            if len(calls) != 1:
                raise ValueError("RPent requires one function per decision")
            item = calls[0]["function"]
            name, raw = item["name"], item["arguments"]
            data = json.loads(raw) if isinstance(raw, str) else raw
            if name not in validators or not validators[name].is_valid(data):
                raise ValueError("Invalid or undeclared RPent function call")
            if name == "finish":
                outcome.update(stop_reason="policy_stop", finish=data)
                break
            if name == "observe":
                continue
            envelope = dict(data)
            args = envelope.pop("args")
            request = envelope["request_id"]
            if request not in sent and envelope["observation_id"] != view["observation"]["id"]:
                raise ValueError("RPent action refers to a stale observation")
            tools.resolve(name, args)
            reply = episode.call(name, args, **envelope)
            sent.add(request)
            recent.append(
                {"tool": name, "request_id": request, "receipt": authoring.public_text(reply["receipt"])[:4096]}
            )
        episode.finish()
        return outcome
