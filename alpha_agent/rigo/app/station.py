"""Rigo read-only handoff. There is no reset / actuation path in this module."""

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
import shutil
from time import monotonic, time
from urllib.parse import urlsplit
from uuid import uuid4

from ..core.digest import fingerprint
from ..core.jsonio import read_json, write_json
from ..recording.bundle import EpisodeBundle


@asynccontextmanager
async def cap_connection(endpoint):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    url = urlsplit(endpoint)
    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "::1")
        or not url.port
        or url.username
        or url.password
        or url.path.rstrip("/") != "/mcp"
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a loopback HTTP /mcp/ endpoint, optionally through a private tunnel")
    async with streamable_http_client(endpoint) as (reader, writer, _):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            yield client


async def _episode(station, directory, index, config):
    episode_id = uuid4().hex
    session_id = station.describe()["controller"]["runtime_id"]
    case = {"id": f"observe-{index}", "task": "Read-only acquisition", "reset": "none"}
    provenance = {
        "episode_id": episode_id,
        "session_id": session_id,
        "station": station.describe(),
        "config_sha256": fingerprint(config),
        "budget": {"observations": 1, "controls": 0},
    }
    bundle = (
        EpisodeBundle(directory, case, driver="station", mode="observe", recording="turns", provenance=provenance)
        if directory
        else None
    )
    result = dict(
        episode_id=episode_id,
        session_id=session_id,
        case_id=case["id"],
        task_success=None,
        verification="inconclusive",
        score={"scored": False},
        controls=0,
        calls=1,
        status="infrastructure_error",
        execution_status="failed",
        termination_reason="observation_failed",
        reason="observation_failed",
    )
    try:
        if bundle:
            bundle.emit("session.started", case)
        from PIL import Image

        started = monotonic()
        reply = await station.observe(episode_id)
        result["observation_rpc_s"] = monotonic() - started
        # A truncated capture can still carry both JPEG markers.
        for camera, frame in reply["images"].items():
            with Image.open(BytesIO(frame), formats=("JPEG",)) as image:
                if image.width * image.height > 4096 * 4096:
                    raise ValueError(f"Oversized station frame for {camera}")
                image.load()
        obs = reply["observation"]
        observation_id = f"{session_id}:{obs['observation_seq']}"
        result.update(
            status="completed",
            execution_status="ok",
            reason="observation_complete",
            termination_reason="observation_complete",
            observation_id=observation_id,
            timestamp_s=obs["timestamp_s"],
        )
        if bundle:
            refs = {}
            for number, (camera, frame) in enumerate(reply["images"].items()):
                refs[camera] = f"frame-{number}.jpg"
                (directory / refs[camera]).write_bytes(frame)
            write_json(directory / "observation.json", {**obs, "id": observation_id, "images": refs})
            bundle.emit(
                "observation.captured", {"observation_id": observation_id, "images": refs}, request_id=episode_id
            )
        return result
    finally:
        if bundle:
            bundle.emit("session.finished", result)
            bundle.finalize(result, complete=result["status"] == "completed")


async def observe_station(config, *, output=None, doctor=False, connect=cap_connection):
    """One borrowed session, two observation episodes. Any missing evidence fails closed."""
    report = {
        "schema": "rigo.station/v1",
        "status": "NOT_READY",
        "mode": "observe",
        "motion_ready": False,
        "task_ready": False,
        "checks": [],
        "episodes": [],
        "command_rpc_delta": None,
        "started_s": time(),
    }
    if output is not None:
        output = Path(output)
        output.mkdir(mode=0o700, parents=True, exist_ok=False)

    def check(name, actual, expected, passed):
        report["checks"].append(
            dict(
                name=name,
                actual=actual,
                expected=expected,
                passed=passed,
                reason=None if passed else name,
                timestamp_s=time(),
            )
        )
        if not passed:
            raise ValueError(f"{name} mismatch")

    try:
        from alpha_gym import attach_station

        if not isinstance(config, dict):
            raise ValueError("Expected a station configuration object")
        check(
            "configuration",
            sorted(config),
            ["backend", "endpoint", "expected", "mode"],
            set(config) == {"backend", "endpoint", "expected", "mode"},
        )
        check("backend", config["backend"], "real.yam", config["backend"] == "real.yam")
        check("mode", config["mode"], "observe", config["mode"] == "observe")
        expected = config["expected"]
        report["station_kind"] = expected["station_kind"]
        station_name = os.environ.get("ASPIRE_STATION")
        check("ASPIRE_STATION", station_name, expected["station"], station_name in (None, expected["station"]))
        policy_path = os.environ.get("RIGO_MANAGED_POLICY")
        policy = read_json(Path(policy_path).expanduser()) if policy_path else {}
        ceiling = policy.get("ceilings", {}).get("real.yam", "observe")
        check("managed_ceiling", ceiling, "observe", ceiling == "observe")
        report["operator_context"] = {
            "profile": os.environ.get("ASPIRE_PROFILE"),
            "config_root": os.environ.get("ASPIRE_CONFIG_ROOT"),
            "managed_policy_sha256": fingerprint(policy),
            "model": "unused",
            "evaluation": "unscored",
        }
        if output:
            free = shutil.disk_usage(output).free
            check("recording_bytes_free", free, ">= 16777216", free >= 16 * 1024 * 1024)
        async with asyncio.timeout(60), connect(config["endpoint"]) as client:
            station = await attach_station(client, expected=expected, checks=report["checks"])
            report["attachment"] = station.describe()
            try:
                for index in range(1 if doctor else 2):
                    directory = output / "episodes" / f"{index:05d}" if output else None
                    episode = await _episode(station, directory, index, config)
                    report["episodes"].append(episode)
            finally:
                await station.close()
        report["status"] = "OBSERVE_READY"
    except Exception as error:
        while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
            error = error.exceptions[0]
        report["blocker"] = f"{type(error).__name__}: {error}"
        report["checks"].append(
            dict(
                name="connection_or_evidence",
                actual=report["blocker"],
                expected="complete",
                passed=False,
                reason=report["blocker"],
                timestamp_s=time(),
            )
        )
    counts = [item["actual"] for item in report["checks"] if item["name"] == "command_rpc_count"]
    if len(counts) > 1 and all(type(i) is int for i in counts):
        report["command_rpc_delta"] = counts[-1] - counts[0]
    report["ended_s"] = time()
    if output:
        write_json(output / "ready.json", report)
    return report
