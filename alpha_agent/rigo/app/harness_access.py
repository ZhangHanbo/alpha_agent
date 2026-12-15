"""Checks available to hosted decision adapters without access to evaluator or recorder internals."""

from ..core.digest import fingerprint
from ..recording.bundle import has_private_fields


def revision_digest(candidate: dict) -> str:
    """Use the same canonical encoding as the host when rehearsing an RSI candidate."""
    return fingerprint(candidate)


def require_public_view(view: dict) -> None:
    """Reject any privileged fields before image encoding or model transport."""
    if has_private_fields(view):
        raise ValueError("Private evaluator data in the public harness view")
