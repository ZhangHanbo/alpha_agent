"""Compatibility re-exports for standalone tool profiles."""

from ...core.digest import fingerprint as fingerprint
from .definitions import (
    REGISTRY as REGISTRY,
    ResolvedTools as ResolvedTools,
    ToolDefinition as ToolSpec,
    resolve as resolve,
)


__all__ = ["REGISTRY", "ResolvedTools", "ToolSpec", "fingerprint", "resolve"]
