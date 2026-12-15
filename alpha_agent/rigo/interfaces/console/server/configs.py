"""Expose hosted task profiles through the console's local HTTP API."""

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from ....app.launch import LaunchCatalog
from . import http_error, json_body


class ProfileCatalog:
    def __init__(self, config_paths, local_config, *, models=None):
        self.launch = LaunchCatalog(config_paths, local_config, models=models)

    def catalog(self, _request):
        rows = []
        for name, path in sorted(self.launch.configs.items()):
            try:
                config = self.launch.load(path)
            except (ValueError, OSError):
                continue
            rows.append(
                {
                    "id": name,
                    "backend": config.get("backend"),
                    "task": config.get("label", config.get("task", config.get("task_id", name))),
                    "driver": (config.get("policy") or {}).get("kind"),
                    "faults": bool(config.get("fault_matrix")),
                    "config": str(path),
                }
            )
        return JSONResponse(rows)

    async def launch_catalog(self, request):
        try:
            value = await run_in_threadpool(self.launch.catalog, check=request.query_params.get("check_model"))
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            raise http_error(str(error)) from error
        return JSONResponse(value)

    def _cases(self, request, *, include_methods):
        name = request.path_params["config"]
        if name not in self.launch.configs and name not in self.launch.packages().packages:
            raise http_error("Unknown task configuration", 404)
        split = request.query_params.get("split", "development")
        try:
            return self.launch.cases(name, split, include_methods=include_methods)
        except (ValueError, OSError, RuntimeError) as error:
            raise http_error(str(error)) from error

    def catalog_cases(self, request):
        return JSONResponse(self._cases(request, include_methods=False))

    def launch_cases(self, request):
        return JSONResponse(self._cases(request, include_methods=True))

    def resolve_launch(self, payload):
        try:
            return self.launch.resolve(payload)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            raise http_error(str(error)) from error

    async def resolve_config(self, request):
        payload = await json_body(request)
        selection = await run_in_threadpool(self.resolve_launch, payload)
        return JSONResponse(selection.export_config())

    def routes(self):
        return [
            Route("/api/configs", self.catalog),
            Route("/api/configs/{config}/cases", self.catalog_cases),
            Route("/api/launch/catalog", self.launch_catalog),
            Route("/api/launch/tasks/{config}/cases", self.launch_cases),
            Route("/api/config/resolve", self.resolve_config, methods=["POST"]),
        ]
