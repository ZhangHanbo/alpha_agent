"""ASPIRE-style development repairs and independent fresh-reset replay."""

from functools import partial
import json

from ._method import (
    artifact_source,
    code_prompt,
    execute,
    feedback,
    finish,
    model_text,
    observation_message,
    positive_count,
    public_text,
    python_source,
)


def describe():
    return {"vision": True, "tool_calls": False, "accepts_artifact": True, "mode": "frozen"}


def run_episode(episode, model, tools, *, artifact=None, settings=None):
    source = artifact_source(artifact)
    return finish(episode, [execute(episode, tools, source, settings or {})])


def prepare(development, model, tools, *, settings=None):
    settings = settings or {}
    max_attempts = positive_count(settings, "max_attempts", 3, 12)
    system = code_prompt(
        tools,
        "Author a complete policy for this development case. Repair the previous policy from its public feedback "
        "when present. The repaired policy must work from a fresh reset, including all earlier steps.",
        settings,
    )
    history = []
    source = None

    def draft(episode):
        nonlocal source
        scene = observation_message(episode.observe(), include_images=settings.get("vision", True))
        source = python_source(model_text(model.complete([system, *history, scene])))
        program = execute(episode, tools, source, settings)
        after = public_text(episode.observe()) if not episode.finished else None
        history[:] = [
            {"role": "assistant", "content": source},
            {
                "role": "user",
                "content": "Previous public trial feedback: "
                + json.dumps(
                    {
                        "execution": feedback(program),
                        "observation": after,
                    }
                ),
            },
        ]
        return finish(episode, [program])

    for _ in range(max_attempts):
        tested = development.run(draft)
        if not tested["success"] or tested["status"] != "completed":
            continue
        artifact = {"program": source}
        replay = partial(run_episode, model=None, tools=tools, artifact=artifact, settings=settings)
        verified = development.run(replay, verify=True)
        if verified["success"] and verified["status"] == "completed":
            return artifact
        history.append({"role": "user", "content": "Fresh-reset replay did not validate the previous program."})
    raise ValueError("No ASPIRE candidate passed development and fresh-reset verification")
