"""Expose an original-style episode through the shared MCP transport."""

from copy import deepcopy

from mcp.types import Tool, ToolAnnotations

from .bridge import RigoBridge as SessionBridge
from .bridge import observation_payload, tool_result
from .stdio import serve_bridge


_ACTION_FIELDS = {"request_id", "observation_id", "args"}
_IDENTIFIER = {"type": "string", "minLength": 1, "maxLength": 128}
_EMPTY_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}


class RigoMcpBridge(SessionBridge):
    """Give an external planner the original tool envelope and episode observations."""

    def tool_specs(self):
        return [
            Tool(
                name="observe",
                description="Read the current episode observation, camera images and tool profile identity.",
                inputSchema=deepcopy(_EMPTY_ARGUMENTS),
                annotations=ToolAnnotations(
                    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
                ),
            ),
            Tool(
                name="finish",
                description="End this simulator episode after attempting the task and save its evaluator result.",
                inputSchema=deepcopy(_EMPTY_ARGUMENTS),
                annotations=ToolAnnotations(
                    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
                ),
            ),
            *[
                Tool(
                    name=tool["name"],
                    description=(
                        f"{tool['description']} Pass a unique request ID and the ID from the latest observation. "
                        "Reuse the request ID and original observation ID when retrying the identical call."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "request_id": deepcopy(_IDENTIFIER),
                            "observation_id": deepcopy(_IDENTIFIER),
                            "args": deepcopy(tool["parameters"]),
                        },
                        "required": ["request_id", "observation_id", "args"],
                        "additionalProperties": False,
                    },
                )
                for tool in self.session.tools
            ],
        ]

    def _snapshot(self):
        observation, images = observation_payload(self.session.observation)
        return {
            "observation": observation,
            "tool_profile_sha256": self.session.tool_profile_sha256,
            "episode_finished": self.session.finished,
        }, images

    def _call(self, name, arguments):
        if name in {"observe", "finish"}:
            return self._observe_or_finish(name, arguments)

        if (
            set(arguments) != _ACTION_FIELDS
            or not isinstance(arguments["args"], dict)
            or any(
                not isinstance(arguments[key], str) or not 0 < len(arguments[key]) <= 128
                for key in ("request_id", "observation_id")
            )
        ):
            return tool_result({"status": "rejected", "reason": "invalid_envelope"}, is_error=True)
        call = {"id": arguments["request_id"], "tool": name, "args": arguments["args"]}
        receipt = self.session.dispatch(call, observation_id=arguments["observation_id"])
        if self.on_turn is not None:
            self.on_turn(call, receipt)
        payload, images = self._snapshot()
        payload["receipt"] = receipt
        return tool_result(payload, images, is_error=receipt["status"] != "ok")


def serve_stdio(session, *, on_turn=None, on_finish=None):
    """Serve a bound session until stdin closes and return its evaluator result."""
    bridge = RigoMcpBridge(session, on_turn=on_turn, on_finish=on_finish)
    return serve_bridge(bridge, "rigo-simulation")
