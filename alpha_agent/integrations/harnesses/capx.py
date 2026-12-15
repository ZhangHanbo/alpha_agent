"""CaP-X M2-style code revision with RGB and feedback on one reset."""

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
    python_source,
)


REQUIRES_IMAGES = True


def describe():
    return {"vision": True, "tool_calls": False, "accepts_artifact": True, "mode": "online"}


def run_episode(episode, model, tools, *, artifact=None, settings=None):
    settings = settings or {}
    if artifact is not None:
        return finish(episode, [execute(episode, tools, artifact_source(artifact), settings)])
    max_turns = positive_count(settings, "max_turns", 3, 12)
    messages = [
        code_prompt(
            tools,
            "Revise the program from execution output and current camera evidence. "
            "After the first attempt, reply FINISH or REGENERATE followed by the next program. "
            "The simulator stays at its current state between programs.",
            settings,
        ),
        observation_message(episode.observe(), include_images=True, require_images=True),
    ]
    runs = []
    for turn in range(max_turns):
        text = model_text(model.complete(messages))
        if turn and text == "FINISH":
            break
        source = python_source(text.removeprefix("REGENERATE\n"))
        result = execute(episode, tools, source, settings)
        runs.append(result)
        if episode.finished or turn + 1 == max_turns:
            break
        messages.extend(
            [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Execution feedback: " + json.dumps(feedback(result))},
                observation_message(episode.observe(), include_images=True, require_images=True),
            ]
        )
    if episode.finished:
        # Preserve the program exception for diagnosis. A native end during
        # the last call already produced a terminal attempt and a host score.
        return {"stop_reason": "episode_finished", "error": None, "program_runs": runs}
    return finish(episode, runs)
