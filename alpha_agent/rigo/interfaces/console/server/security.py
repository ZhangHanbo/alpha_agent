"""Loopback authentication and response security for the console."""

from hmac import compare_digest

from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse


_COOKIE = "rigo_console"


def _constant_time(value, expected):
    return compare_digest((value or "").encode(), expected.encode())


class LocalAccess:
    def __init__(self, app, *, token, port):
        self.app, self.token = app, token
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        request = Request({**scope, "type": "http"})
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        local_origin = origin is None or origin == f"http://{host}"
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        authenticated = _constant_time(token, self.token) or _constant_time(request.cookies.get(_COOKIE), self.token)
        allowed = host in self.hosts and authenticated and local_origin
        if not allowed:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            bootstrap = (
                host in self.hosts
                and local_origin
                and request.url.path == "/"
                and request.method == "GET"
                and _constant_time(request.query_params.get("token"), self.token)
            )
            if bootstrap:
                response = RedirectResponse(
                    "/", status_code=303, headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}
                )
                response.set_cookie(_COOKIE, self.token, httponly=True, samesite="strict")
            else:
                response = JSONResponse({"error": "Console authentication required"}, status_code=403)
            await response(scope, receive, send)
            return

        async def guarded_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", ()),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"cache-control", b"no-store"),
                    (
                        b"content-security-policy",
                        b"default-src 'none'; script-src 'self'; "
                        b"style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                        b"connect-src 'self'; media-src 'self'; base-uri 'none'; frame-ancestors 'none'",
                    ),
                ]
            await send(message)

        await self.app(scope, receive, guarded_send)
