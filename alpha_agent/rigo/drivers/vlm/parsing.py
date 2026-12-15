"""Parse typed tool responses and train on their serialized forms."""

import json
import re

from ...core.jsonio import compact_json as _json


_JSON_FENCE = re.compile(r"```json[ \t]*\r?\n(.*)\r?\n```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK = re.compile(r"\A\s*<think>(.*?)</think>\s*(.*)\Z", re.DOTALL)


def prompt_opens_thinking(rendered):
    """Return True when the rendered prompt leaves an unclosed <think> block."""
    if not isinstance(rendered, str):
        return False
    return rendered.rfind("<think>") > rendered.rfind("</think>")


def split_thinking(response, *, prompt_opened_thinking=False):
    """Extract an optional <think>...</think> trace and the remaining payload."""
    if not isinstance(response, str):
        return None, response
    match = _THINK_BLOCK.fullmatch(response)
    if match is not None:
        return match.group(1).strip(), match.group(2)
    if prompt_opened_thinking and "</think>" in response:
        thinking, payload = response.split("</think>", 1)
        thinking = thinking.lstrip()
        if thinking.startswith("<think>"):
            thinking = thinking[len("<think>") :]
        return thinking.strip(), payload
    return None, response


def parse_response(response, ordinal, *, allow_thinking=False, prompt_opened_thinking=False, rigo=False):
    """Parse one JSON object, optionally preceded by a <think> block or wrapped in a JSON fence."""

    def object_from_pairs(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate key")
        return value

    def reject_constant(_):
        raise ValueError("nonfinite number")

    candidate = response
    if allow_thinking:
        thinking, candidate = split_thinking(response, prompt_opened_thinking=prompt_opened_thinking)
        if prompt_opened_thinking and thinking is None:
            return response
    try:
        payload = candidate.strip()
        fence = _JSON_FENCE.fullmatch(payload)
        if fence is not None:
            payload = fence.group(1)
        value = json.loads(payload, object_pairs_hook=object_from_pairs, parse_constant=reject_constant)
    except (ValueError, AttributeError):
        return response
    if value == {"finish": True} and type(value["finish"]) is bool:
        return None
    if rigo and value == {"escalate": True} and type(value["escalate"]) is bool:
        return value
    if (
        rigo
        and isinstance(value, dict)
        and {"tool", "args"}
        <= value.keys()
        <= {
            "tool",
            "args",
            "intent",
            "phase",
            "proposal_id",
        }
    ):
        return {"id": f"turn-{ordinal}", **value}
    if isinstance(value, dict) and set(value) == {"tool", "args"}:
        return {"id": f"turn-{ordinal}", **value}
    return response


def answer_for(call):
    if call is None:
        return '{"finish":true}'
    if not isinstance(call, dict) or not {"tool", "args"} <= call.keys():
        raise ValueError("An SFT target must be a tool call or an explicit finish")
    return _json({key: call[key] for key in ("tool", "args", "intent", "phase", "proposal_id") if key in call})


def format_sft_target(turn, *, prompt_opened_thinking=False, enable_thinking=False):
    """Format an SFT response string while respecting thinking-enabled chat templates."""
    response = turn["response"]
    thinking = turn.get("thinking")
    if isinstance(thinking, str) and thinking.strip():
        cleaned = thinking.strip()
        if prompt_opened_thinking:
            return f"{cleaned}\n</think>\n{response}"
        if enable_thinking:
            return f"<think>\n{cleaned}\n</think>\n{response}"
    if prompt_opened_thinking:
        return f"\n</think>\n{response}"
    return response
