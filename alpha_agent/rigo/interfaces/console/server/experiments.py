"""Preview and run a bounded series of normal console-owned sessions."""

import asyncio
from contextlib import suppress
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from ....app.methods import BUILTINS
from ....app.preview import preview_batch, preview_episode
from ....core.digest import fingerprint
from . import http_error, json_body


class ExperimentRoutes:
    def __init__(self, profiles, live):
        self.profiles, self.live = profiles, live
        self.jobs = []
        self.running = None
        self.active = None

    def _inventory(self, change=None):
        try:
            catalog = self.profiles.launch.packages()
            return catalog.inventory() if change is None else catalog.set_enabled(change)
        except (ValueError, OSError, RuntimeError) as error:
            raise http_error(str(error)) from error

    def plugins(self, _request):
        return JSONResponse(self._inventory())

    async def enable(self, request):
        payload = await json_body(request)
        if not isinstance(payload, dict):
            raise http_error("Provide the package ID, digest and enablement")
        return JSONResponse(await run_in_threadpool(self._inventory, payload))

    def _resolve(self, payload):
        items = payload.get("selections") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not 1 <= len(items) <= 64:
            raise http_error("Select 1 to 64 episodes")
        selections, rows = [], []
        for item in items:
            selection = self.profiles.resolve_launch(item)
            if (
                not selection.modern
                or selection.step_mode
                or selection.config["runtime"]["mode"] == "supervised"
                or (selection.driver in BUILTINS and BUILTINS[selection.driver][1] in {"manual", "external"})
            ):
                raise http_error("Experiments require an automatic method with step approvals turned off")
            selections.append(selection)
            rows.append(preview_episode(selection.config, selection.case, item["task"], selection.driver))
        revision = fingerprint([selection.export_config() for selection in selections])
        if "revision" in payload and payload["revision"] != revision:
            raise http_error("The experiment configuration changed. Preview it again", 409)
        return selections, {**preview_batch(rows), "revision": revision}

    async def preview(self, request):
        _, plan = await run_in_threadpool(self._resolve, await json_body(request))
        return JSONResponse(plan)

    async def start(self, request):
        selections, plan = await run_in_threadpool(self._resolve, await json_body(request))
        if self.running and not self.running.done():
            raise http_error("An experiment is already running", 409)
        job = {
            "id": uuid4().hex[:12],
            "status": "running",
            "completed": 0,
            "count": len(selections),
            "errors": [],
            "session_ids": [],
            "recordings": [],
        }
        self.jobs = [job, *self.jobs[:15]]
        self.running = asyncio.create_task(self._execute(job, selections))
        return JSONResponse({**plan, "id": job["id"]}, status_code=202)

    def _check_packages(self, config):
        task = config.get("extensions", {})
        policy = config.get("policy", {})
        if task.get("task") or policy.get("plugin"):
            catalog = self.profiles.launch.packages()
            if task.get("task"):
                catalog.require(task["task"], task["digest"])
            if policy.get("plugin"):
                catalog.require(policy["plugin"], policy["digest"])

    async def stop(self, request):
        if not self.jobs or self.jobs[0]["id"] != request.path_params["id"]:
            raise http_error("Unknown active experiment", 404)
        job = self.jobs[0]
        if job["status"] != "running":
            raise http_error("Experiment is no longer running", 409)
        job["status"] = "stopping"
        session = self.active
        if session is not None:
            with suppress(ValueError):
                await run_in_threadpool(session.command, {"kind": "stop"})
        return JSONResponse({"accepted": True}, status_code=202)

    async def _execute(self, job, selections):
        try:
            for selection in selections:
                await run_in_threadpool(self._check_packages, selection.config)
                if job["status"] == "stopping":
                    job["status"] = "stopped"
                    return
                session = self.active = self.live.start_session(selection)
                job["session_ids"].append(session.id)
                await run_in_threadpool(session.join)
                self.active = None
                result = session.summary()
                job["recordings"].append({key: result[key] for key in ("id", "run", "episode", "status")})
                if result["status"] == "failed":
                    raise RuntimeError(result.get("error") or "Session failed")
                if (
                    job["status"] == "stopping"
                    or result.get("reason") == "operator_stop"
                    or result.get("driver") == "manual"
                ):
                    job["status"] = "stopped"
                    return
                job["completed"] += 1
            job["status"] = "completed"
        except Exception as error:
            job["errors"].append(str(error))
            job["status"] = "failed"
        finally:
            self.active = None

    async def index(self, _request):
        return JSONResponse(self.jobs)

    async def shutdown(self):
        if self.running:
            self.running.cancel()
            with suppress(asyncio.CancelledError):
                await self.running

    def routes(self):
        return [
            Route("/api/plugins", self.plugins),
            Route("/api/plugins/enable", self.enable, methods=["POST"]),
            Route("/api/experiments", self.index),
            Route("/api/experiments/preview", self.preview, methods=["POST"]),
            Route("/api/experiments/start", self.start, methods=["POST"]),
            Route("/api/experiments/{id}/stop", self.stop, methods=["POST"]),
        ]
