"""Store operator judgments beside the sealed episodes they describe."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.open_task import OPEN_TABLETOP_TASK
from ..core.clock import wall_time
from ..core.digest import file_sha256
from ..core.jsonio import read_json, write_json
from ..recording.commands import safe_file


REVIEW_VERSION = "rigo.operator-review/v1"


class ReviewConflict(ValueError):
    """An episode is still recording or its sealed identity changed."""


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    verdict: Literal["met", "unmet", "uncertain"]
    note: str = Field(default="", max_length=4000)


def _review_target(episode):
    manifest_path = safe_file(episode, "manifest.json")
    manifest = read_json(manifest_path)
    if manifest.get("case", {}).get("task_id") != OPEN_TABLETOP_TASK:
        raise FileNotFoundError("Operator review is available for open episodes")
    if manifest.get("complete") is not True or not manifest.get("ended"):
        raise ReviewConflict("Operator review requires a completed open episode")
    result = read_json(safe_file(episode, "result.json"))
    if result.get("status") != "completed" or (result.get("score") or {}).get("scored") is not False:
        raise ReviewConflict("The open episode has no completed unscored result")
    target = episode.parent.parent / "reviews" / f"{episode.name}.json"
    if target.parent.is_symlink() or target.is_symlink():
        raise FileNotFoundError("Unsafe review path")
    return target, file_sha256(manifest_path)


def _existing(target, digest):
    review = read_json(target)
    if review.get("version") != REVIEW_VERSION or review.get("manifest_sha256") != digest:
        raise ReviewConflict("The review belongs to a different sealed episode")
    return review


def read_review(episode):
    return _existing(*_review_target(episode))


def save_review(episode, payload):
    try:
        value = ReviewInput.model_validate(payload)
    except ValidationError as error:
        raise ValueError("Choose met, unmet, or uncertain and provide a note of at most 4000 characters") from error
    target, digest = _review_target(episode)
    if target.exists():
        _existing(target, digest)
    target.parent.mkdir(exist_ok=True)
    if target.parent.is_symlink() or target.is_symlink():
        raise FileNotFoundError("Unsafe review path")
    review = {
        "version": REVIEW_VERSION,
        "manifest_sha256": digest,
        "verdict": value.verdict,
        "note": value.note.strip(),
        "reviewed_at": wall_time(),
    }
    write_json(target, review)
    return review
