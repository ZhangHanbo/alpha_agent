"""Bind a hosted episode to MCP Streamable HTTP."""

from contextlib import asynccontextmanager, contextmanager
from secrets import compare_digest
import socket
from threading import Thread
from time import monotonic, sleep

from .bridge import RigoBridge
from .server import build_server


def make_http_server(
    session,
    token,
    *,
    host_header,
    on_finish=None,
    before_call=None,
    on_turn=None,
    record_policy_view=False,
):
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.applications import Starlette
    from starlette.datastructures import Headers
    from starlette.responses import Response
    from starlette.routing import Route

    bridge = RigoBridge(
        session,
        on_finish=on_finish,
        before_call=before_call,
        on_turn=on_turn,
        record_policy_view=record_policy_view,
    )
    server = build_server(bridge, "rigo")

    security = TransportSecuritySettings(allowed_hosts=[host_header], allowed_origins=[f"http://{host_header}"])
    manager = StreamableHTTPSessionManager(app=server, json_response=True, security_settings=security, max_sessions=4)
    authorization = f"Bearer {token}".encode("ascii")

    class Endpoint:
        async def __call__(self, scope, receive, send):
            headers = Headers(scope=scope)
            if headers.get("host") != host_header or (
                headers.get("origin") and headers["origin"] != f"http://{host_header}"
            ):
                await Response(status_code=403)(scope, receive, send)
            elif not compare_digest(headers.get("authorization", "").encode("latin-1"), authorization):
                await Response(status_code=401)(scope, receive, send)
            else:
                await manager.handle_request(scope, receive, send)

    @asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            yield

    return Starlette(routes=[Route("/mcp", Endpoint(), methods=["POST", "DELETE"])], lifespan=lifespan), bridge


@contextmanager
def attach_http(session, token, *, on_finish=None, before_call=None, on_turn=None, record_policy_view=False):
    """Expose one console-owned episode over an ephemeral loopback listener."""
    import uvicorn

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        host_header = f"127.0.0.1:{sock.getsockname()[1]}"
        app, bridge = make_http_server(
            session,
            token,
            host_header=host_header,
            on_finish=on_finish,
            before_call=before_call,
            on_turn=on_turn,
            record_policy_view=record_policy_view,
        )
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, timeout_graceful_shutdown=2))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 5
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.01)
            if not server.started:
                raise RuntimeError("Rigo MCP HTTP listener did not start")
            yield f"http://{host_header}/mcp", bridge
        finally:
            server.should_exit = True
            thread.join(timeout=5)
