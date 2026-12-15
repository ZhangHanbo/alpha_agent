"""Host and child interfaces for a trusted Rigo worker."""

from ...core.errors import ControlAbort as ControlAbort
from .handle import Worker as Worker, open_worker as open_worker
from .host import WorkerHost
from .rpc import load_backend as _load


def serve_legacy_rpc(fd, module, telemetry_fd=None, frames_fd=None, *, legacy=True):
    WorkerHost(module, telemetry_fd, frames_fd, builder=_load).serve(fd, legacy=legacy)


_serve = serve_legacy_rpc
