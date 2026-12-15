"""Assemble the local console server and launch it on loopback."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import webbrowser

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse
from starlette.routing import Route

from ...app.remote_models import ModelProfiles
from . import replay
from .server import http_error, json_error
from .server import replay as replay_routes
from .server.configs import ProfileCatalog
from .server.deployment import DeploymentRoutes
from .server.experiments import ExperimentRoutes
from .server.live import LiveRoutes
from .server.security import LocalAccess


_STATIC = Path(__file__).parent / "static"


def homepage(_request):
    return FileResponse(_STATIC / "index.html", media_type="text/html")


def asset(request):
    try:
        name = request.path_params["path"]
        path = replay.contained(_STATIC, name)
        if not path.is_file() or path.suffix not in {".js", ".css", ".svg"}:
            raise FileNotFoundError(name)
    except FileNotFoundError as error:
        raise http_error("Asset not found", 404) from error
    return FileResponse(path)


def create_app(runs_root, *, token, port=8765, config_paths=(), external=None, local_config=None):
    """Build the console ASGI app over an explicitly configured recordings root."""
    runs_root = Path(runs_root).expanduser().resolve()
    models = ModelProfiles(local_config)
    profiles = ProfileCatalog(config_paths, local_config, models=models)
    live = LiveRoutes(runs_root, profiles, external, models=models)

    experiments = ExperimentRoutes(profiles, live)
    deployment = DeploymentRoutes(runs_root, local_config)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            await deployment.shutdown()
            await experiments.shutdown()
            await live.shutdown()
            await run_in_threadpool(models.close)

    routes = [
        Route("/", homepage),
        Route("/assets/{path:path}", asset),
        *replay_routes.routes(runs_root),
        *profiles.routes(),
        *live.routes(),
        *experiments.routes(),
        *deployment.routes(),
    ]
    app = Starlette(routes=routes, lifespan=lifespan, exception_handlers={HTTPException: json_error})
    app.add_middleware(LocalAccess, token=token, port=port)
    return app


def serve_console(runs, *, host="127.0.0.1", port=8765, config_paths=(), open_browser=True, local_config=None):
    import uvicorn

    if host not in {"127.0.0.1", "localhost"} or not 1 <= port <= 65535:
        raise ValueError("The Rigo console requires IPv4 loopback and an explicit port")
    token = secrets.token_urlsafe(32)
    url = f"http://{host}:{port}/?token={token}"
    print(f"Rigo console  {url}", flush=True)
    app = create_app(runs, token=token, port=port, config_paths=config_paths, local_config=local_config)
    if open_browser:

        async def ready():
            webbrowser.open(url, new=2)

        original = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(inner):
            async with original(inner):
                asyncio.get_running_loop().call_later(0.35, lambda: asyncio.create_task(ready()))
                yield

        app.router.lifespan_context = lifespan
    uvicorn.run(app, host=host, port=port, access_log=False)
