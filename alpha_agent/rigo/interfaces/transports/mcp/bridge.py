"""Encode MCP responses and serialize verified session calls."""

import base64
import io
import json
from threading import Lock

from mcp.types import CallToolResult, ImageContent, TextContent, Tool, ToolAnnotations
import numpy as np
from PIL import Image

from copy import deepcopy
from ....contracts import TOOL_CALL_SCHEMA, EffectClass
from ....runtime.drive import actor_context


_EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}


def json_data(value):
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def tool_result(payload, images=(), *, is_error=False):
    encoded = json.dumps(payload, default=json_data, allow_nan=False, separators=(",", ":"))
    content = [TextContent(type="text", text=encoded)]
    for name, rgb in images:
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        content.extend(
            [
                TextContent(type="text", text=f"Camera {name}"),
                ImageContent(
                    type="image", data=base64.b64encode(buffer.getvalue()).decode("ascii"), mimeType="image/png"
                ),
            ]
        )
    return CallToolResult(content=content, structuredContent=json.loads(encoded), isError=is_error)


def observation_payload(observation):
    metadata = {key: observation[key] for key in ("id", "instruction", "proprio")}
    if observation.get("stale"):
        metadata["stale"] = True
    metadata["cameras"] = []
    images = []
    for name, camera in observation["cameras"].items():
        view = {key: camera[key] for key in ("frame", "intrinsics", "camera_to_world") if key in camera}
        view.update(name=name, depth_available="depth" in camera)
        if "rgb" in camera:
            height, width = camera["rgb"].shape[:2]
            view.update(width=width, height=height)
            images.append((name, camera["rgb"]))
        metadata["cameras"].append(view)
    return metadata, images


class RigoBridge:
    """Serialize calls and finalize the bound session once per client finish."""

    explicit_finish = False

    def __init__(self, session, *, on_turn=None, on_finish=None, before_call=None, record_policy_view=False):
        self.session = session
        self.on_turn = on_turn
        self.on_finish = on_finish
        self.before_call = before_call
        self.record_policy_view = record_policy_view
        self.failure = None
        self._lock = Lock()
        self._finish_notified = False

    def _finish(self, reason):
        options = {"sample": {}, "policy_observation": self._policy_view()} if self.record_policy_view else {}
        result = self.session.finish(reason, **options)
        if self.on_finish is not None and not self._finish_notified:
            self.on_finish(result)
            self._finish_notified = True
        return result

    def call(self, name, arguments):
        with self._lock:
            if self.failure is None:
                try:
                    return self._call(name, arguments)
                except Exception as error:
                    self.failure = error
            return tool_result({"status": "error", "reason": "infrastructure_error"}, is_error=True)

    def _observe_or_finish(self, name, arguments):
        if arguments:
            return tool_result({"status": "rejected", "reason": "invalid_arguments"}, is_error=True)
        if name == "finish":
            self._finish("policy_stop")
            return tool_result({"status": "ok", "episode_finished": True})
        payload, images = self._snapshot()
        return tool_result(payload, images)

    def tool_specs(self):
        tools = [
            Tool(
                name="observe",
                description="Read the shared Rigo context and current camera images.",
                inputSchema=_EMPTY,
                annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
            ),
            Tool(
                name="describe_tool",
                description="Read a tool's effect, limits, and reliability card.",
                inputSchema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
                annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
            ),
            Tool(
                name="finish",
                description="End the episode and durably save the evaluator result.",
                inputSchema=_EMPTY,
                annotations=ToolAnnotations(idempotentHint=True, openWorldHint=False),
            ),
        ]
        for spec in self.session.specs.values():
            if self.session.describe_tool(spec.name)["state"] == "disabled":
                continue
            schema = deepcopy(TOOL_CALL_SCHEMA)
            del schema["properties"]["tool"]
            schema["required"].remove("tool")
            schema["properties"]["args"] = spec.parameters
            tools.append(
                Tool(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=schema,
                    annotations=ToolAnnotations(readOnlyHint=spec.effect == EffectClass.NONE, openWorldHint=False),
                )
            )
        return tools

    def _snapshot(self):
        context = self.session.context()
        observation = context.pop("observation")
        metadata, images = observation_payload(observation)
        metadata["robot"] = observation["robot"]
        metadata.update({key: observation[key] for key in ("base_pose", "fixtures", "objects") if key in observation})
        return {
            **context,
            "observation": metadata,
            "episode_finished": self.session.finished,
            "tool_profile_sha256": self.session.tool_profile_sha256,
        }, images

    def _policy_view(self):
        return actor_context(self.session.context())["observation"]

    def _call(self, name, arguments):
        if name in {"observe", "finish"}:
            result = self._observe_or_finish(name, arguments)
            if name == "finish" and not result.isError:
                self.explicit_finish = True
            return result
        if name == "describe_tool":
            if (
                set(arguments) == {"name"}
                and isinstance(arguments["name"], str)
                and arguments["name"] in self.session.specs
            ):
                return tool_result(self.session.describe_tool(arguments["name"]))
            return tool_result({"status": "rejected", "reason": "tool_unavailable"}, is_error=True)
        if self.before_call is not None and not self.before_call():
            return tool_result({"status": "rejected", "reason": "operator_stop"}, is_error=True)
        call = {**arguments, "tool": name}
        options = {"policy_observation": self._policy_view()} if self.record_policy_view else {}
        receipt = self.session.dispatch(call, **options)
        if self.on_turn is not None:
            self.on_turn(call, receipt)
        payload, images = self._snapshot()
        payload["receipt"] = receipt
        return tool_result(payload, images, is_error=receipt["status"] != "ok")
