"""Run RPent's API planner against a single episode owned by RIGO."""

from asyncio import Runner
from base64 import b64decode
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from urllib.parse import urlsplit

from alpha_agent.rigo.app.bundles import write_new_json


SYSTEM_PROMPT = (
    "Complete the RIGO task using the exposed tools. Start with observe. "
    "For each action, use the observation ID from the view that informed it. "
    "Send a unique request ID for each new call and reuse the original IDs when retrying an identical call. "
    "For contact actions declare the expected effect in intent. Verify progress with receipts and fresh images. "
    "Observe and action responses include the available camera images. The read_image archive is unavailable. "
    "Call finish with a status and summary when you conclude the task. RIGO evaluates the result."
)

FINISH_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
        "summary": {"type": "string"},
    },
    "required": ["status", "summary"],
    "additionalProperties": False,
}

_AGENT_FIELDS = {
    "model", "provider", "base_url", "max_turns", "max_tokens", "timeout_s", "no_images", "reasoning_effort",
}
_OUTPUT_LOCK = Lock()


@dataclass(frozen=True)
class _Runtime:
    planner: object
    max_turns: int
    _runner: Runner = field(default_factory=Runner, repr=False, compare=False)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def close(self):
        self._runner.close()

    @property
    def model_identity(self):
        model = self.planner.model
        model_type = type(model)
        return {"name": model.model_name, "system": model.system,
                "class": f"{model_type.__module__}.{model_type.__qualname__}"}

    async def _solve(self, instruction, toolkit):
        # ApiAgentLoop.solve uses a fresh loop. Keep the SDK's async transport
        # on this run's loop, including HTTP clients supplied by the caller.
        async with self.planner.model:
            return await self.planner._solve(SYSTEM_PROMPT, instruction, toolkit, self.max_turns, None)

    def solve(self, instruction, toolkit):
        try:
            return self._runner.run(self._solve(instruction, toolkit))
        finally:
            toolkit.set_tool_budget(None)


def resolve_runtime(agent, *, model=None):
    """Resolve a reusable RPent planner with an optional injected SDK model."""
    try:
        from pydantic_ai.models import Model
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.planner.api_loop import ApiAgentLoop
        from rpent.planner.base import build_api_model
    except ImportError as error:
        raise RuntimeError(
            "The RPent harness requires RPent and its core dependencies in the host Python environment"
        ) from error

    if unknown := agent.keys() - _AGENT_FIELDS:
        raise ValueError(f"Unknown RPent agent settings: {sorted(unknown)}")
    max_turns = agent.get("max_turns", 100)
    max_tokens = agent.get("max_tokens", 8192)
    timeout = agent.get("timeout_s", 1200)
    no_images = agent.get("no_images", False)
    for name, value in (("max_turns", max_turns), ("max_tokens", max_tokens)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"RPent {name} must be a positive integer")
    if type(timeout) not in (float, int) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("RPent timeout_s must be finite and positive")
    if type(no_images) is not bool:
        raise ValueError("RPent no_images must be a boolean")
    base_url = agent.get("base_url")
    if base_url is not None:
        if not isinstance(base_url, str):
            raise ValueError("RPent base_url must be an HTTP(S) URL")
        endpoint = urlsplit(base_url)
        if not endpoint.hostname or endpoint.scheme not in {"http", "https"}:
            raise ValueError("RPent base_url must be an HTTP(S) URL")
        if endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
            raise ValueError("RPent base_url cannot include credentials, a query, or a fragment")
    if model is None:
        name, provider = agent.get("model"), agent.get("provider")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("RPent API needs a model identifier or an injected Pydantic AI Model")
        if provider is not None:
            if not isinstance(provider, str) or not provider or ":" in provider:
                raise ValueError("RPent provider must be a provider name")
            if ":" not in name:
                name = f"{provider}:{name}"
            elif name.split(":", 1)[0] != provider:
                raise ValueError("RPent provider does not match the model identifier")
        model = build_api_model(name, base_url)
    elif not isinstance(model, Model):
        raise TypeError("The injected RPent model must implement Pydantic AI's Model class")
    planner = ApiAgentLoop(
        model=model, dashboard_events=NullDashboardEventSink(), max_tokens=max_tokens,
        reasoning_effort=agent.get("reasoning_effort", "none"), no_images=no_images,
        timeout_s=timeout, interactive=False,
    )
    return _Runtime(planner, max_turns)


@contextmanager
def _planner_output():
    import rpent.utils.logging as rpent_logging

    # RPent's schema renderer needs the process-wide output directory even
    # when no schema contains a path placeholder. Its initializer has no
    # matching reset, so preserve both globals along with the logger settings.
    with _OUTPUT_LOCK, TemporaryDirectory(prefix="alpha-agent-rpent-") as directory:
        output, initialized = rpent_logging._output_dir, rpent_logging._log_initialized
        logger = rpent_logging.get_logger()
        handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
        try:
            rpent_logging._log_initialized = False
            rpent_logging.init_output_dir(directory)
            yield
        finally:
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
            for handler in handlers:
                logger.addHandler(handler)
            logger.setLevel(level)
            logger.propagate = propagate
            rpent_logging._output_dir, rpent_logging._log_initialized = output, initialized


class _HostedToolkit:
    """Expose the existing RIGO tool declarations through RPent's scheduler."""

    def __init__(self, episode, dashboard_events):
        from rpent.memory.manager import MemoryManager
        from rpent.tools.toolkit import Toolkit

        from alpha_agent.rigo.interfaces.transports.mcp.bridge import RigoBridge

        self.episode = episode
        self.bridge = RigoBridge(episode.session, on_finish=episode.save)
        self.tools = {tool.name: tool for tool in self.bridge.tool_specs()}
        self.scheduler = Toolkit(dashboard_events=dashboard_events, memory=MemoryManager(episode.bundle.directory))
        self.stop_requested = None
        self.stop_error = None

    @property
    def state(self):
        raise RuntimeError("Read camera images from the RIGO observe and action responses")

    def list_tools(self):
        return tuple(
            SimpleNamespace(
                name=tool.name,
                description=tool.description,
                input_schema=FINISH_SCHEMA if tool.name == "finish" else tool.inputSchema,
            )
            for tool in self.tools.values()
        )

    def set_tool_budget(self, limit):
        self.scheduler.set_tool_budget(limit)

    @property
    def tool_calls_used(self):
        return self.scheduler.tool_calls_used

    @property
    def tool_limit_reached(self):
        return self.scheduler.tool_limit_reached

    def resume_calls(self):
        self.scheduler.resume_calls()

    def tool_operation(self, *, readonly):
        return self.scheduler.tool_operation(readonly=readonly)

    def cancel_active_and_wait(self):
        self.scheduler.cancel_active_and_wait()

    def _request_stop(self):
        try:
            self.stop_requested = self.episode.stop()
        except (OSError, RuntimeError) as error:
            self.stop_requested = False
            self.stop_error = f"{type(error).__name__}: {error}"

    def execute_tool(self, name, arguments):
        from rpent.tools.base import ToolResult
        from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded, current_tool_operation

        declaration = self.tools.get(name)
        if declaration is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            # RIGO dispatch is serialized. Exclusive admission also leaves queued calls cancellable.
            with self.tool_operation(readonly=False):
                unregister = None
                if name != "finish" and not declaration.annotations.readOnlyHint:
                    unregister = current_tool_operation().on_cancel(self._request_stop)
                try:
                    self.scheduler.raise_if_cancelled()
                    result = self.bridge.call(name, {} if name == "finish" else arguments)
                finally:
                    if unregister is not None:
                        unregister()
        except ToolCancelled as error:
            return ToolResult(data={"error": str(error), "code": "tool_cancelled", "interrupted": True})
        except ToolLimitExceeded as error:
            return ToolResult(data={"error": str(error), "code": "tool_limit"})
        payload = result.structuredContent
        if name == "finish" and not result.isError:
            payload = {**payload, "_finish": True, "status": arguments["status"], "summary": arguments["summary"]}
        images = [b64decode(block.data, validate=True) for block in result.content
                  if block.type == "image" and block.mimeType == "image/png"]
        return ToolResult(data=payload, images=images)


def run_episode(episode, runtime, *, prompt=None):
    """Run the planner and return its advisory outcome and transcript reference."""
    toolkit = _HostedToolkit(episode, runtime.planner.dashboard_events)
    instruction = episode.session.observation["instruction"]
    if prompt:
        instruction = f"{instruction}\n\n{prompt}"
    try:
        with _planner_output():
            result = runtime.solve(instruction, toolkit)
    finally:
        toolkit.scheduler.close()
    error = result.error
    if toolkit.bridge.failure is not None:
        failure = toolkit.bridge.failure
        error = f"{type(failure).__name__}: {failure}"
    directory = episode.bundle.directory
    transcript = directory / "agent" / "rpent-transcript.json"
    transcript.parent.mkdir(exist_ok=True)
    metadata = {
        "finish": result.finish_result, "stop_reason": result.stop_reason, "error": error, "stats": result.stats,
        "stop_requested": toolkit.stop_requested, "stop_error": toolkit.stop_error,
        "transcript": transcript.relative_to(directory).as_posix(),
    }
    write_new_json(transcript, {**metadata, "messages": result.messages})
    return metadata
