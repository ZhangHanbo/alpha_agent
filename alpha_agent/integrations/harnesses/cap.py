"""Generate a Code-as-Policies script and recursively synthesize missing helpers."""

import ast
import builtins

from ._method import (
    artifact_source,
    code_prompt,
    execute,
    finish,
    model_text,
    observation_message,
    positive_count,
    python_source,
)


MOVE_TO_POSE_EXAMPLE = '''def move_to_pose(ctx, *, arm, position, frame="world", rotation=None):
    """Move to a CAP-style pose using Rigo metres and a rotation vector in radians."""
    args = {"arm": arm, "position": position, "frame": frame, "mode": "absolute"}
    if rotation is not None:
        args["rotation"] = rotation
    return ctx.call("ee_move", args)
'''


def describe():
    return {"vision": False, "tool_calls": False, "accepts_artifact": True, "mode": "online"}


def _missing_calls(tree, available):
    bound = set(available)
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, node)
    return {name: node for name, node in calls.items() if name not in bound}


def with_helpers(source, model, tools, settings, messages, *, available_names=None):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    budget = positive_count(settings, "max_helpers", 6, 16)
    available = set(vars(builtins)) | {"ctx", "call", "observe", *(spec["name"] for spec in tools.specs)}
    if available_names is not None:
        available = set(available_names) | set(vars(builtins))
    # Top-level declarations from the original program remain available to the helpers.
    available.update(
        node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    )
    helpers = []
    attempted = set()

    def fill(tree, code):
        for name, call in _missing_calls(tree, available).items():
            if name in attempted:
                continue
            if len(attempted) >= budget:
                raise ValueError("CaP helper synthesis budget exhausted")
            attempted.add(name)
            expression = ast.get_source_segment(code, call) or name
            request = {
                "role": "user",
                "content": f"Synthesize the missing helper for `{expression}`. Return exactly one Python function "
                f"definition named {name}, with no execution at module scope. "
                f"Use the existing declared robot tools. Code containing the call:\n{code}",
            }
            helper = python_source(model_text(model.complete([*messages, request])))
            if len(helper.encode()) > 8 << 10:
                raise ValueError("Synthesized helper exceeds 8 KiB")
            try:
                helper_tree = ast.parse(helper)
            except SyntaxError as exc:
                raise ValueError(f"Invalid Python for CaP helper {name}") from exc
            if (
                len(helper_tree.body) != 1
                or not isinstance(definition := helper_tree.body[0], ast.FunctionDef)
                or definition.name != name
                or definition.decorator_list
            ):
                raise ValueError(f"Expected one undecorated function named {name}")
            available.add(name)
            fill(helper_tree, helper)
            helpers.append(helper)

    fill(tree, source)
    return "\n\n".join([*helpers, source])


def run_episode(episode, model, tools, *, artifact=None, settings=None):
    settings = settings or {}
    if artifact is None:
        prompt = code_prompt(
            tools,
            "Compose the robot solution as Python. Put geometric reasoning and reusable helpers in the code. "
            "For example, read a fresh observation before grounding the next action, then inspect its receipt.",
            settings,
        )
        if any(spec["name"] == "ee_move" for spec in tools.specs):
            prompt["content"] += "\nExample adapter from a pose helper to the canonical tool:\n" + MOVE_TO_POSE_EXAMPLE
        messages = [prompt, observation_message(episode.observe(), include_images=settings.get("vision", False))]
        source = python_source(model_text(model.complete(messages)))
        source = with_helpers(source, model, tools, settings, messages)
    else:
        source = artifact_source(artifact)
    return finish(episode, [execute(episode, tools, source, settings)])
