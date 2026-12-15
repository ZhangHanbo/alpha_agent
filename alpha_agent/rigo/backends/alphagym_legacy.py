"""Compatibility exports for the frozen v0.1 AlphaGym adapter."""

from .alphagym import legacy_relay as _backend
from .alphagym.legacy_relay import ARMS as ARMS, OVERHEAD as OVERHEAD, PIN as PIN
from .alphagym.legacy_relay import AlphaGym as AlphaGym, RelayTeacher as RelayTeacher, ToolFailure as ToolFailure
from .alphagym.legacy_relay import build as build, oracle_policy as oracle_policy


def __getattr__(name):
    return getattr(_backend, name)
