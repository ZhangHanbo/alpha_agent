"""Clocks shared by run and episode artifacts."""

from datetime import UTC, datetime


def wall_time() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")
