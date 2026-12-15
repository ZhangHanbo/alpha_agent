"""HTTP and WebSocket routes for console-owned live sessions."""

import asyncio
from collections import deque
from contextlib import suppress
from threading import Lock
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect

from ..live import LiveSession
from . import http_error, json_body, query_after


class LiveRoutes:
    RECENT_LIMIT = 8

    def __init__(self, runs_root, profiles, external, *, models=None):
        self.runs_root, self.profiles, self.external = runs_root, profiles, external
        self.sessions = {}
        self._recent = deque()
        self._lock = Lock()
        self.models = models

    def _registered(self):
        with self._lock:
            return list(self.sessions.values())

    def _retire(self, session_id):
        with self._lock:
            self._recent.append(session_id)
            while len(self._recent) > self.RECENT_LIMIT:
                self.sessions.pop(self._recent.popleft(), None)

    def index(self, _request):
        return JSONResponse([session.summary() for session in reversed(self._registered())])

    async def shutdown(self):
        sessions = self._registered()
        for session in sessions:
            with suppress(ValueError):
                session.command({"kind": "stop"})
        await asyncio.gather(*(run_in_threadpool(session.join, 3) for session in sessions))

    def find_session(self, request):
        with self._lock:
            session = self.sessions.get(request.path_params["id"])
        if session is None:
            raise http_error("Unknown live session", 404)
        return session

    async def launch(self, request):
        payload = await json_body(request)
        selection = await run_in_threadpool(self.profiles.resolve_launch, payload)
        session = self.start_session(selection)
        return JSONResponse(session.snapshot(), status_code=201)

    def start_session(self, selection):
        self.runs_root.mkdir(parents=True, exist_ok=True)
        directory = self.runs_root / f"console-{uuid4().hex[:12]}" / "episodes" / "00000"
        session = LiveSession(
            selection.config,
            selection.case,
            directory,
            driver=selection.driver,
            step_mode=selection.step_mode,
            external=self.external,
            models=self.models,
            on_finished=self._retire,
        )
        with self._lock:
            self.sessions[session.id] = session
        session.start()
        return session

    def snapshot(self, request):
        return JSONResponse(
            self.find_session(request).snapshot(
                query_after(request.query_params), evaluator=request.query_params.get("evaluator") == "1"
            )
        )

    async def command(self, request):
        session = self.find_session(request)
        try:
            await run_in_threadpool(session.command, await json_body(request))
        except (ValueError, RuntimeError) as error:
            raise http_error(str(error)) from error
        return JSONResponse({"accepted": True}, status_code=202)

    def live_frame(self, request):
        session = self.find_session(request)
        try:
            payload = session.image(request.path_params["camera"], request.query_params.get("version"))
        except ValueError as error:
            raise http_error(str(error), 409) from error
        if payload is None:
            raise http_error("Live camera not available", 404)
        return Response(payload, media_type="image/jpeg")

    async def feed(self, websocket):
        try:
            session = self.find_session(websocket)
            cursor = query_after(websocket.query_params)
        except HTTPException:
            await websocket.close(code=1008)
            return
        evaluator = websocket.query_params.get("evaluator") == "1"
        await websocket.accept()
        version = -1
        try:
            while True:
                value = session.snapshot(cursor, evaluator=evaluator)
                if value["version"] != version:
                    await websocket.send_json(value)
                    cursor, version = value["cursor"], value["version"]
                if value["status"] in {"finished", "failed"}:
                    await websocket.close()
                    return
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.2)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    continue
        except (RuntimeError, WebSocketDisconnect):
            return

    def routes(self):
        return [
            Route("/api/live", self.index),
            Route("/api/live", self.launch, methods=["POST"]),
            Route("/api/live/{id}", self.snapshot),
            Route("/api/live/{id}/command", self.command, methods=["POST"]),
            Route("/api/live/{id}/frame/{camera}", self.live_frame),
            WebSocketRoute("/api/live/{id}/feed", self.feed),
        ]
