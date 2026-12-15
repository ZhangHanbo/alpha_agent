"""HTTP routes for recorded runs and their sidecars."""

from pathlib import Path

import numpy as np
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from ....app.reviews import ReviewConflict, read_review, save_review
from .. import replay
from . import http_error, json_body, query_after


def _selected(root, request, *, episode=False):
    name = request.query_params.get("run", "")
    key = request.query_params.get("episode", "")
    if not name or (episode and (not key or Path(key).name != key or key in {".", ".."})):
        raise http_error("Select a run and episode" if episode else "Select a run")
    try:
        path = replay.contained(root, name)
        return (name, key, replay.contained(path, f"episodes/{key}")) if episode else path
    except FileNotFoundError as error:
        raise http_error("Run or episode does not exist", 404) from error


def _state_curves(episode):
    try:
        archive = replay.contained(episode, "state/robot.npz")
    except FileNotFoundError:
        return {}
    with np.load(archive, allow_pickle=False) as values:
        times = next((values[key] for key in ("sim_time_s", "time_s", "time") if key in values), None)
        if times is None or times.ndim != 1 or len(times) < 2:
            return {}
        skip = max(1, (len(times) + 1499) // 1500)
        series = {}
        for key in values.files:
            if "gripper" not in key and "joint" not in key:
                continue
            data = values[key]
            if data.ndim == 0 or data.shape[0] != len(times) or data.dtype.kind not in "buif":
                continue
            data = data[::skip].reshape((len(times[::skip]), -1))
            for column, values_column in enumerate(data.T[:16]):
                title = f"{key} {column + 1}" if data.shape[1] > 1 else key
                series[title] = [float(value) if np.isfinite(value) else None for value in values_column]
        return {"time": times[::skip].tolist(), "series": series}


async def _review(runs_root, request):
    _, _, directory = _selected(runs_root, request, episode=True)
    try:
        if request.method == "GET":
            value = await run_in_threadpool(read_review, directory)
        else:
            value = await run_in_threadpool(save_review, directory, await json_body(request))
    except FileNotFoundError as error:
        raise http_error("Operator review is unavailable", 404) from error
    except ReviewConflict as error:
        raise http_error(str(error), 409) from error
    except ValueError as error:
        raise http_error(str(error)) from error
    return JSONResponse(value)


def routes(runs_root):
    def list_runs(_request):
        return JSONResponse(replay.runs(runs_root))

    def run(request):
        other = None
        if compare := request.query_params.get("compare"):
            try:
                other = replay.contained(runs_root, compare)
            except FileNotFoundError as error:
                raise http_error("Comparison run does not exist", 404) from error
        return JSONResponse(replay.run_detail(_selected(runs_root, request), enrich=True, compare=other))

    def episode(request):
        name, key, directory = _selected(runs_root, request, episode=True)
        return JSONResponse(
            replay.episode_detail(
                runs_root, directory, name, key, evaluator=request.query_params.get("evaluator") == "1"
            )
        )

    def events(request):
        _, _, directory = _selected(runs_root, request, episode=True)
        return JSONResponse(
            replay.events(
                directory,
                after=query_after(request.query_params),
                evaluator=request.query_params.get("evaluator") == "1",
            )
        )

    async def review(request):
        return await _review(runs_root, request)

    def video(request):
        _, _, directory = _selected(runs_root, request, episode=True)
        camera = request.query_params.get("camera", "")
        try:
            if not camera or Path(camera).name != camera or camera in {".", ".."}:
                raise FileNotFoundError(camera)
            path = replay.contained(directory, f"video/{camera}.mp4")
            if not path.is_file():
                raise FileNotFoundError(camera)
        except FileNotFoundError as error:
            raise http_error("Camera video not available", 404) from error
        return FileResponse(path, media_type="video/mp4")

    def frame(request):
        _, _, directory = _selected(runs_root, request, episode=True)
        try:
            payload = replay.frame(directory, request.query_params.get("frame", ""))
        except (ValueError, OSError) as error:
            raise http_error("Recorded frame not available", 404) from error
        return Response(payload, media_type="image/jpeg")

    def state(request):
        _, _, directory = _selected(runs_root, request, episode=True)
        return JSONResponse(_state_curves(directory))

    return [
        Route("/api/runs", list_runs),
        Route("/api/run", run),
        Route("/api/episode", episode),
        Route("/api/review", review, methods=["GET", "PUT"]),
        Route("/api/events", events),
        Route("/api/video", video),
        Route("/api/frame", frame),
        Route("/api/state", state),
    ]
