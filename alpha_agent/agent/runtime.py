"""Compatibility entry point for the Rigo worker runtime."""

import sys

from alpha_agent.rigo.app.registry import open_registered_worker as open_worker, worker_module
from alpha_agent.rigo.runtime.worker import ControlAbort as ControlAbort, Worker as Worker, serve_legacy_rpc


__all__ = ["ControlAbort", "Worker", "open_worker"]


if __name__ == "__main__":
    serve_legacy_rpc(int(sys.argv[1]), worker_module(sys.argv[2]), *map(int, sys.argv[3:]))
