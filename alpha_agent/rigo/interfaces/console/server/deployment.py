"""Authenticated simulator-only launches. The station view reads archived reports."""

import asyncio
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from ....app.matrix import VARIATIONS, plan, run_matrix
from ....core.jsonio import read_json
from . import http_error, json_body


class DeploymentRoutes:
    def __init__(self, root, local):
        self.root = root
        self.local = local
        self.task = None
        self.current = None
        self.error = None

    def _catalog(self):
        catalog = {
            "running": self.task is not None and not self.task.done(),
            "current": self.current,
            "error": self.error,
            "groups": [],
            "sessions": [],
            "reports": [],
            "latest": {},
        }
        try:
            frozen = plan(self.local)
            for name, cell in frozen["cells"].items():
                config = cell["config"]
                catalog["groups"].append(
                    dict(
                        id=name,
                        harness=config["harness"]["kind"],
                        model=config["model"]["profile"],
                        tools="matched-arm + plan_motion" if name == "D" else "matched-arm",
                        blocker=cell["blocker"],
                        digests=cell["digests"],
                    )
                )
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            catalog["error"] = str(error)
        for pattern in ("ready.json", "metrics.json", "report.json"):
            candidates = [
                path
                for path in self.root.glob("*/" + pattern)
                if not path.is_symlink() and not path.parent.is_symlink() and path.is_file()
            ]
            for path in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
                try:
                    if path.stat().st_size > 4_000_000:
                        continue
                    report = read_json(path)
                    if pattern == "ready.json" and report.get("schema") == "rigo.station/v1":
                        catalog["sessions"].append({"run": path.parent.name, **report})
                    elif pattern == "metrics.json" and report.get("schema") == "rigo.paired-development/v1":
                        if any(report["groups"].values()):
                            catalog["reports"].append(dict(run=path.parent.name, groups=report["groups"]))
                    elif pattern == "report.json" and (path.parent / "plan.json").is_file():
                        for key, status in report["groups"].items():
                            state = status.get("status", "unknown")
                            if state in ("running", "preflight") and path.parent.name != self.current:
                                state = "unfinished"
                            catalog["latest"].setdefault(
                                key, {"run": path.parent.name, "state": state, "reason": status.get("reason")}
                            )
                except (OSError, ValueError, AttributeError, KeyError, TypeError):
                    continue
        return catalog

    def catalog(self, _request):
        return JSONResponse(self._catalog())

    async def _launch(self, destination, groups):
        try:
            await run_in_threadpool(run_matrix, destination, self.local, groups=groups)
        except Exception as error:
            self.error = str(error)

    async def launch(self, request):
        payload = await json_body(request)
        if (
            not isinstance(payload, dict)
            or set(payload) != {"groups"}
            or not isinstance(payload["groups"], str)
            or payload["groups"] not in (*VARIATIONS, "ABCD")
        ):
            raise http_error("Select one fixed development group or the full matrix")
        groups = payload["groups"]
        catalog = await run_in_threadpool(self._catalog)
        available = {g["id"] for g in catalog["groups"] if not g["blocker"]}
        if not set(groups) <= available:
            raise http_error("Missing required local profiles")
        if self.task and not self.task.done():
            raise http_error("A matrix is already running", 409)
        self.error = None
        self.current = "franka-" + uuid4().hex[:12]
        self.task = asyncio.create_task(self._launch(self.root / self.current, groups))
        return JSONResponse({"run": self.current}, status_code=202)

    async def shutdown(self):
        if self.task:
            await self.task

    def routes(self):
        return [Route("/api/deployment", self.catalog), Route("/api/deployment/matrix", self.launch, methods=["POST"])]
