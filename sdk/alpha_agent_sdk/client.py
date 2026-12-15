"""Dependency-free client for the local Studio development and evaluation host."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from urllib.parse import quote, urlsplit
from uuid import uuid4

from .contracts.harness import is_retired_harness, require_active_harness


class StudioError(RuntimeError):
    """HTTP rejection, invalid response or failed asynchronous operation."""

    def __init__(self, detail: str, *, status: int | None = None, payload: Any = None):
        super().__init__(detail)
        self.status = status
        self.payload = payload


class Report(dict):
    """Portable report. Missing costs remain null on export."""

    def summary(self):
        return self.get("summary", self.get("groups", self))

    def export(self, directory: str | Path) -> Path:
        path = Path(directory) / "report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        return path


class _Catalog:
    def __init__(self, client: StudioClient, name: str):
        self.client, self.name = client, name

    def list(self) -> list[dict]:
        rows = self.client._json(self.name)[self.name]
        if self.name == "harnesses":
            # Older Studio processes may still advertise retired methods.
            key = "name" if self.client.version == "v3" else "id"
            return [row for row in rows if not is_retired_harness(row.get(key))]
        return rows


class Experiment:
    """Reusable handle. Disconnecting or timing out leaves the experiment running."""

    def __init__(self, client: StudioClient, identity: str):
        self.id = identity
        self._client = client
        self._path = f"experiments/{quote(identity, safe='')}"

    def status(self) -> dict:
        return self._client._json(self._path)

    def episodes(self) -> list[dict]:
        return self._client._json(self._path + "/episodes")["episodes"]

    def tasks(self) -> list[dict]:
        """List the scheduled V3 tasks and their current results."""
        return self._client._json(self._path + "/tasks")["tasks"]

    def events(self, *, after: int = 0) -> Iterator[dict]:
        return self._client._events(self._path, after)

    def stop(self) -> dict:
        return self._client._json(self._path + "/stop", {})

    def report(self) -> Report:
        return Report(self._client._json(self._path + "/report"))

    def _settle(self, timeout: float | None) -> dict:
        deadline = None if timeout is None else monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"Waiting for {self.id} timed out. Use experiment(id) to reconnect.")
            result = self._client._json(self._path, timeout=remaining)
            if result["status"] == "completed" or (
                self._client.version == "v3"
                and result["status"] in {"incomplete", "not_delivered", "cancelled", "stopped", "interrupted"}
            ):
                return result
            if result["status"] not in {"queued", "running", "stopping"}:
                raise StudioError(str(result.get("error") or f"{self.id} {result['status']}"), payload=result)
            sleep(0.25 if remaining is None else min(0.25, remaining))

    def wait(self, timeout: float | None = None) -> Report:
        self._settle(timeout)
        return self.report()


class StudioClient:
    """Submit jobs to a loopback Studio server, without importing a simulator."""

    def __init__(self, url: str = "http://127.0.0.1:8766", *, timeout: float = 30, version: str | None = None):
        parsed = urlsplit(url)
        prefix = parsed.path.rstrip("/")
        version = version or ("v3" if prefix == "/api/v3" else "v2")
        if (
            version not in ("v2", "v3")
            or parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username is not None
            or prefix not in {"", f"/api/{version}"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Expected a Studio loopback HTTP origin")
        self.version = version
        self._host = parsed.hostname
        self._port = parsed.port or 80
        self.timeout = timeout
        self.harnesses = _Catalog(self, "harnesses")
        self.environments = _Catalog(self, "environments")
        self.experience = _Catalog(self, "experience")
        self.artifacts = _Catalog(self, "artifacts")
        self.experiments = _Catalog(self, "experiments")

    @contextmanager
    def _open(self, path, data=None, *, headers=None, timeout=None):
        conn = HTTPConnection(self._host, self._port, timeout=min(self.timeout, timeout or self.timeout))
        try:
            body = None if data is None else json.dumps(data, allow_nan=False).encode()
            headers = dict(headers or {})
            if body is not None:
                headers["Content-Type"] = "application/json"
            conn.request("POST" if body is not None else "GET", f"/api/{self.version}/" + path, body, headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raw = response.read(65536).decode(errors="replace")
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = raw
                detail = payload.get("detail") if isinstance(payload, dict) else payload
                raise StudioError(str(detail or response.reason), status=response.status, payload=payload)
            yield response
        finally:
            conn.close()

    def _json(self, path, data=None, *, timeout=None) -> dict:
        with self._open(path, data, timeout=timeout) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise StudioError(f"Unexpected response for {path}")
        return payload

    def _events(self, path: str, after: int) -> Iterator[dict]:
        if type(after) is not int or after < 0:
            raise ValueError("after must be a nonnegative sequence number")
        failures = 0
        while True:
            headers = {"Accept": "text/event-stream", "Last-Event-ID": str(after)}
            try:
                with self._open(path + "/events", headers=headers) as response:
                    fields = []
                    for raw in response:
                        line = raw.decode().rstrip("\r\n")
                        if line.startswith("data:"):
                            fields.append(line[5:].lstrip())
                        elif not line and fields:
                            event = json.loads("\n".join(fields))
                            fields = []
                            if event["seq"] > after:
                                after, failures = event["seq"], 0
                                yield event
                if self._json(path)["status"] not in {"running", "queued", "stopping"}:
                    return
            except (HTTPException, OSError):
                # Only event reads reconnect. No automatic replay of a mutating command.
                if failures >= 3:
                    raise
            if failures >= 3:
                raise StudioError(f"Interrupted event stream for {path}. Resume after sequence {after}.")
            failures += 1
            sleep(0.1 * failures)

    def experiment(self, identity: str) -> Experiment:
        return Experiment(self, identity)

    @property
    def v3(self) -> StudioClient:
        """Access Task and Trial endpoints while preserving the v2 client default."""
        if self.version == "v3":
            return self
        return StudioClient(f"http://{self._host}:{self._port}", version="v3", timeout=self.timeout)

    def task(self, identity: str) -> dict:
        return self.v3._json(f"tasks/{quote(identity, safe='')}")

    def trials(self, task_id: str) -> list[dict]:
        return self.v3._json(f"tasks/{quote(task_id, safe='')}/trials")["trials"]

    def trial(self, identity: str) -> dict:
        return self.v3._json(f"trials/{quote(identity, safe='')}")

    def episode(self, identity: str) -> dict:
        return self._json(f"episodes/{quote(identity, safe='')}")

    def episode_events(self, identity: str, *, after: int = 0) -> Iterator[dict]:
        return self._events(f"episodes/{quote(identity, safe='')}", after)

    def _submit(self, endpoint, harness, environment, task, seeds, options: Mapping) -> Experiment:
        require_active_harness(harness)
        data = {key: value for key, value in options.items() if value is not None}
        data.update(harness=harness, environment=environment, task=task, seeds=list(seeds))
        data.setdefault("id", uuid4().hex)
        if "revision_limits" in data:
            data["revision_limits"] = list(data["revision_limits"])
        result = self._json(endpoint, data)
        return self.experiment(result["id"])

    def develop_async(
        self, *, harness: str, environment: str, task: str, seeds: Iterable[int], **options
    ) -> Experiment:
        return self._submit("development", harness, environment, task, seeds, options)

    def develop(self, *, timeout: float | None = None, **settings) -> str:
        """Wait for preparation and return the immutable artifact ID, including its task-search provenance."""
        result = self.develop_async(**settings)._settle(timeout)
        if not result.get("artifact"):
            raise StudioError("Development finished without a frozen artifact.", payload=result)
        return result["artifact"]

    @staticmethod
    def _config(config):
        if isinstance(config, str | Path):
            config = json.loads(Path(config).read_text(encoding="utf-8"))
        data = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        harness = data.get("harness")
        require_active_harness(harness.get("name") if isinstance(harness, Mapping) else harness)
        # This client already owns its loopback origin. A portable config cannot redirect it.
        data.pop("studio_url", None)
        if "artifact" in data:
            artifact = data.pop("artifact")
            data["tasks"] = [{"artifact": artifact, **task} for task in data["tasks"]]
        return data

    def plan(self, config) -> dict:
        """Resolve the complete V3 schedule without taking a simulation lease."""
        return self.v3._json("experiments/plan", self._config(config))

    def evaluate(self, config=None, **options) -> Experiment:
        """Submit a V3 config or the existing V2 keyword arguments. Supply id for idempotence."""
        if config is None and self.version == "v2" and "tasks" not in options:
            return self._submit(
                "experiments",
                options.pop("harness"),
                options.pop("environment"),
                options.pop("task"),
                options.pop("seeds"),
                options,
            )
        if config is not None and options:
            raise ValueError("Pass a single V3 experiment config")
        data = self._config(options if config is None else config)
        data.setdefault("id", uuid4().hex)
        result = self.v3._json("experiments", data)
        if result["id"] != data["id"]:
            raise StudioError("Studio returned a different experiment ID")
        return self.v3.experiment(result["id"])
