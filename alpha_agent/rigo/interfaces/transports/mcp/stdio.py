"""Bind a hosted episode to MCP stdio."""

import anyio
from mcp.server.stdio import stdio_server

from .bridge import RigoBridge
from .server import build_server


def serve_bridge(bridge, name):
    """Serve a bound episode on stdio and finalize it when the client closes."""
    server = build_server(bridge, name)

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    try:
        anyio.run(run)
        if bridge.failure is not None:
            raise bridge.failure
        return bridge._finish("client_eof")
    except BaseException as error:
        bridge.session.finish("client_error", error=f"{type(error).__name__}: {error}")
        raise


def serve_stdio(session, *, on_turn=None, on_finish=None, on_close=None):
    bridge = RigoBridge(session, on_turn=on_turn, on_finish=on_finish)
    result = serve_bridge(bridge, "rigo")
    if on_close is not None:
        on_close(bridge.explicit_finish)
    return result
