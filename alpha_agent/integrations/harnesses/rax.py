"""RAX-style tool exploration, controller compilation, and exact rehearsal."""

import json

from ._method import (
    artifact_source,
    code_prompt,
    execute,
    finish,
    model_text,
    observation_message,
    positive_count,
    public_text,
    python_source,
)

TOOL_BINDINGS = {
    "rax.libero-pro": {
        "libero_step": "native_step",
        "libero_pixel_to_position": {"tool": "project_target", "wrapper": "pixel_xy"},
    },
}


def describe():
    return {"vision": True, "tool_calls": True, "accepts_artifact": True, "mode": "frozen"}


def run_episode(episode, model, tools, *, artifact=None, settings=None):
    source = artifact_source(artifact)
    return finish(episode, [execute(episode, tools, source, settings or {}, entrypoint="main")])


def _explore(episode, model, tools, settings):
    view = episode.observe()
    names = {spec["name"] for spec in tools.specs}
    functions = [
        {"type": "function", "function": {key: spec[key] for key in ("name", "description", "parameters")}}
        for spec in tools.specs
    ]
    messages = [
        {
            "role": "system",
            "content": "Explore the robot task with these tools and inspect their receipts. "
            "Choose at most one tool per decision. End exploration by returning text without a tool call.",
        },
        observation_message(view, include_images=settings.get("vision", True)),
    ]
    trace = []
    max_turns = positive_count(settings, "max_turns", 8, 32)
    for _ in range(max_turns):
        completion = model.complete(messages, tools=functions)
        calls = completion.tool_calls
        if not calls:
            break
        if len(calls) != 1:
            messages.append({"role": "user", "content": "Return only one tool call per decision."})
            continue
        item = calls[0]
        function = item["function"]
        arguments = json.loads(function["arguments"])
        name = function["name"]
        if name not in names or not isinstance(arguments, dict):
            raise ValueError("Exploration selected an undeclared tool or invalid arguments")
        result = episode.call(name, arguments, observation_id=view["observation"]["id"])
        public = public_text(result)
        trace.append({"name": name, "arguments": arguments, "result": public})
        messages.extend(
            [
                {"role": "assistant", "content": completion.text or "", "tool_calls": list(calls)},
                {"role": "tool", "tool_call_id": item["id"], "content": public},
            ]
        )
        if episode.finished:
            break
        view = result
        messages.append(observation_message(view, include_images=settings.get("vision", True)))
    end = finish(episode, [])
    return trace, end


def prepare(development, model, tools, *, settings=None):
    settings = settings or {}
    trace = []
    instruction = ""

    def explore(episode):
        nonlocal instruction
        instruction = episode.observe()["observation"]["instruction"]
        records, outcome = _explore(episode, model, tools, settings)
        trace.extend(records)
        return outcome

    development.run(explore)
    if not trace:
        raise ValueError("RAX exploration produced no tool evidence")
    messages = [
        code_prompt(
            tools,
            "Compile a reusable controller from the exploratory trace. Re-ground every target "
            "at runtime, check receipts and include recoverable fallback steps.",
            settings,
            entrypoint="main",
        ),
        {"role": "user", "content": json.dumps({"instruction": instruction, "exploration": trace})},
    ]
    artifact = {"program": python_source(model_text(model.complete(messages)))}
    rehearsed = development.run(
        lambda episode: run_episode(episode, None, tools, artifact=artifact, settings=settings), verify=True
    )
    if not rehearsed["success"] or rehearsed["status"] != "completed":
        raise ValueError("RAX controller failed fresh-reset rehearsal")
    return artifact
