"""Shared prompt, artifact, and execution utilities for code policies."""

from dataclasses import asdict
from hashlib import sha256
import re

from ._observation import camera_blocks, dump, public_payload
from .program import run_program


_FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)


def model_text(result):
    text = result.text
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 128 << 10:
        raise ValueError("Code author must return nonempty text within 128 KiB")
    return text.strip()


def python_source(text):
    fenced = _FENCE.findall(text)
    if len(fenced) > 1 or (not fenced and "```" in text):
        raise ValueError("Return one complete Python program")
    return (fenced[0] if fenced else text).strip()


def artifact_source(artifact):
    if not isinstance(artifact, dict) or not isinstance(artifact.get("program"), str):
        raise ValueError("A frozen Python program artifact is required")
    return artifact["program"]


def public_text(snapshot):
    return dump(public_payload(snapshot))


def observation_message(snapshot, *, include_images=False, require_images=False):
    text = public_text(snapshot)
    images = camera_blocks(snapshot) if include_images else []
    if require_images and not images:
        raise ValueError("This workflow requires an RGB observation")
    if not images:
        return {"role": "user", "content": text}
    content = [{"type": "text", "text": text}, *images]
    return {"role": "user", "content": content}


def code_prompt(tools, workflow, settings, *, entrypoint="script"):
    entry = (
        "Define main(ctx) and put the entire controller in that function."
        if entrypoint == "main"
        else ("Write a Python script that performs the task when executed.")
    )
    return {
        "role": "system",
        "content": (
            f"{workflow}\n{entry} Work only through the declared tools. "
            "Use observe() or ctx.observe(), and call(name, args) or ctx.call(name, args). Each call returns "
            "one dict. Use result['receipt'] for status, verification and execution, result['observation'] for the "
            "public observation, and stop calling tools when result['episode_finished'] is true. Never unpack a tuple. "
            "Return normally after an unsuccessful tool call so that replanning can use its evidence. "
            "The runner uses the current observation unless you "
            "provide observation_id explicitly. Each named tool is also a Python function taking keyword arguments. "
            "Read evidence from the receipts. Return one complete Python program.\n"
            f"Tools: {dump(tools.specs)}\n{settings.get('instructions', '')}"
        ),
    }


def execute(episode, tools, source, settings, *, entrypoint="script"):
    result = run_program(episode, tools, source, entrypoint=entrypoint, timeout=settings.get("program_timeout_s", 30))
    return {**asdict(result), "program": source, "program_sha256": sha256(source.encode()).hexdigest()}


def feedback(result):
    return {key: result[key] for key in ("stdout", "stderr", "error")}


def finish(episode, runs):
    error = runs[-1]["error"] if runs else None
    if error is None:
        episode.finish()
    return {"stop_reason": "program_error" if error else "program_finished", "error": error, "program_runs": runs}


def positive_count(settings, name, default, maximum):
    value = settings.get(name, default)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value
