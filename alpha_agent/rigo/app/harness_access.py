"""Checks available to hosted decision adapters without access to evaluator or recorder internals."""

from ..recording.bundle import has_private_fields


def require_public_view(view: dict) -> None:
    """Reject any privileged fields before image encoding or model transport."""
    if has_private_fields(view):
        raise ValueError("Private evaluator data in the public harness view")
