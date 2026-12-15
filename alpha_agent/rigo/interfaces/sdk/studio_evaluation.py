"""Use Studio's loopback API without importing a CAP checkout or exposing host credentials."""

from alpha_agent_sdk.client import StudioClient

from ...app.config import local_settings
from ...core.digest import fingerprint


_BINDINGS = ("model", "tools", "init_mode", "experience", "library_digest")


def _request(config, files, prepared):
    if config.environment not in {"libero-pro", "robocasa"} or not config.seeds or not config.task:
        raise ValueError("Studio expects a simulation environment, a task and distinct seeds")
    if files.role == "development":
        raise ValueError("Studio supports task_debugging preparation only")
    if (
        config.settings
        or config.partition != "development"
        or any(
            field is not None
            for field in (config.case_ids, config.cases, config.env_options, config.max_controls_per_call)
        )
    ):
        raise ValueError("Studio accepts named server-side profiles and seeds only")
    if any(value is not None and not isinstance(value, str) for value in (config.tools, config.experience)):
        raise ValueError("Studio tool and experience profiles must be names")
    settings = {
        k: v
        for k, v in config.to_dict().items()
        if k
        not in {
            "backend",
            "contract",
            "studio_url",
            "partition",
            "settings",
        }
    }
    if files.role == "task_debugging":
        settings.update(revision_limits=[0], continual=False)
    if prepared:
        if set(config.seeds).intersection(prepared["provenance"]["seeds"]):
            raise ValueError("Preparation and scoring seeds must be disjoint")
        for name, value in prepared["studio_bindings"].items():
            if settings.setdefault(name, value) != value:
                raise ValueError(f"Studio preparation requires its original {name}")
        settings["artifact"] = prepared["artifact"]
    return {"id": files.id, **settings}


def _preparation(report, settings, metrics):
    provenance = report.get("provenance") or {}
    # Studio's HTTP schema may expose integer costs as floats. The event ledger
    # retains the exact JSON values over which the host computed its digest.
    if metrics is not None and metrics == report.get("metrics"):
        report["metrics"] = metrics
    if (
        not isinstance(report.get("artifact"), str)
        or not report["artifact"]
        or report.get("role") != "task_debugging"
        or not report.get("metrics")
        or provenance.get("scope") != "target_task"
        or (provenance.get("harness") or {}).get("name") != settings["harness"]
        or provenance.get("source_id") != settings["id"]
        or provenance.get("seeds") != settings["seeds"]
        or provenance.get("metrics_digest") != fingerprint(report.get("metrics"))
    ):
        raise ValueError("Studio preparation is missing its frozen artifact or matching provenance")
    report["trials"] = report.pop("episodes")
    return report


def studio(config, files, prepared, local):
    settings = _request(config, files, prepared)
    url = config.studio_url or local_settings(local)[0].get("studio_url", "http://127.0.0.1:8766")
    client = StudioClient(url)
    binding = {k: settings[k] for k in ("harness", "environment", "task")}
    files.begin({**binding, "studio_url": url}, [{"seed": s} for s in config.seeds], prepared)
    submit = client.evaluate if files.role == "scoring" else client.develop_async
    job = submit(**settings)
    if job.id != files.id:
        raise ValueError("Studio returned a different experiment ID")
    report = job.wait()
    resolved = job.status()["config"]
    report["studio_bindings"] = {k: resolved[k] for k in _BINDINGS if resolved.get(k) is not None}
    if any(resolved.get(k) != settings[k] for k in _BINDINGS if k in settings):
        raise ValueError("Studio component bindings differ from the requested profiles")
    metrics = None
    for event in job.events():
        files.emit(event["type"], event["data"])
        if event["type"] == "development.completed":
            metrics = event["data"].get("metrics")
    if files.role != "scoring":
        return _preparation(report, settings, metrics)
    if prepared:
        source = report.get("task_preparation") or {}
        if source.get("artifact_id") != prepared["artifact"] or source.get("source_id") != prepared["id"]:
            raise ValueError("Studio scored a different preparation")
    return report
