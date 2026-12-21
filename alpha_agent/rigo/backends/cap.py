"""Explicit CAP deployment. Import the optional runtime only for a local CAP request."""

ENVIRONMENTS = frozenset(("libero-pro", "robocasa"))


def route(request, machine, *, portable=False):
    """Route before method discovery. Never silently retry on a different host."""
    backend = request.get("backend")
    tasks = request.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, dict) for t in tasks):
        raise ValueError("Expected a nonempty V3 tasks list")
    if any(not isinstance(t.get("environment"), str) for t in tasks):
        raise ValueError("Every task requires a named environment")
    environments = {t["environment"] for t in tasks}
    if "studio_url" in request:
        if backend not in (None, "studio"):
            raise ValueError("studio_url requires backend=studio")
        backend = "studio"
    if backend is None:
        mapping = machine.get("evaluation_backends", {})
        if not isinstance(mapping, dict):
            raise ValueError("evaluation_backends must map environment names to deployment names")
        selected = [mapping.get(env) for env in environments]
        if any(name not in ("cap", None) for name in selected):
            raise ValueError("Only local CAP bindings are supported in evaluation_backends")
        if "cap" in selected:
            if None in selected:
                raise ValueError("Use a single deployment for every task")
            backend = "cap"
        else:
            # Keep the historical default of each front door.
            backend = "studio" if not portable and environments <= ENVIRONMENTS else "native"
    if backend == "cap" and not environments <= ENVIRONMENTS:
        raise ValueError("backend=cap requires libero-pro or robocasa tasks")
    if backend not in ("cap", "native", "studio"):
        raise ValueError("Unknown V3 backend")
    return backend


def resolve(request, *, local, registry, config=None, check=False, probe=False):
    """Bind a local runtime without importing or constructing an HTTP application."""
    from ..evaluation.v3.config import validate_request

    request = {**request, "backend": "cap"}
    validate_request(request)
    try:
        from cap_harness.integration.rigo.local import resolve as bind
    except ImportError as exc:
        raise ValueError(f"Install a compatible CAP runtime for backend=cap ({exc})") from exc

    return bind(request, local=local, registry=registry, config=config, check=check, probe=probe)


def create_backend(**bindings):
    """Compatibility for Studio releases that construct individual workers via Rigo."""
    from cap_harness.hosted.cap_backend import CAPBackend

    return CAPBackend(**bindings)
