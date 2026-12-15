"""Compatibility exports for the Runtime V2 Flexiv T08 backend."""

from .alphagym import t08 as _backend
from .alphagym.t08 import PICKS as PICKS, SCHEDULE as SCHEDULE, TASK_ID as TASK_ID, T08 as T08, build as build


def __getattr__(name):
    return getattr(_backend, name)
