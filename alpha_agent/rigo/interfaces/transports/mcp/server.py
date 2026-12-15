"""Bind a Rigo bridge to the common MCP request handlers."""

import anyio
from mcp.server.lowlevel import Server


def build_server(bridge, name):
    """Bind a bridge to the MCP request handlers for either transport."""
    server = Server(name)

    @server.list_tools()
    async def list_tools():
        return bridge.tool_specs()

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        # The shared dispatcher validates tool arguments and records rejected turns.
        return await anyio.to_thread.run_sync(bridge.call, name, arguments)

    return server
