"""Episode recording and offline evidence tools."""

from importlib import import_module


_EXPORTS = {
    "EpisodeBundle": ".bundle", "RECORDING_LEVELS": ".bundle", "finish_run": ".bundle", "start_run": ".bundle",
    "compare_replay": ".commands", "export_html": ".commands", "inspect_bundle": ".commands",
    "read_events": ".commands", "read_trace": ".commands", "validate_bundle": ".commands",
    "WorkerRecorder": ".worker",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)
