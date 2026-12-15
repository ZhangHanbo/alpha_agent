"""Case identity and validation for the open tabletop environment."""

from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from ..core.errors import ConfigError
from .context import Case


OPEN_TABLETOP_TASK = "open_tabletop"
OPEN_TABLETOP_PROFILE = "alphagym_tabletop_open"
OPEN_TABLETOP_SCENE = "nine_block_tabletop"
OPEN_TABLETOP_SEED = 1562026851
MAX_OPEN_INSTRUCTION_LENGTH = 4_000


class OpenCase(Case):
    scene_id: str
    instruction: str
    instruction_sha256: str


def make_open_case(instruction: object, *, scene_id: object = OPEN_TABLETOP_SCENE) -> OpenCase:
    """Bind a user instruction to the allowlisted deterministic reset."""
    if scene_id != OPEN_TABLETOP_SCENE:
        raise ConfigError("Unknown open tabletop scene")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ConfigError("Enter a nonempty instruction for Open Tabletop")
    instruction = instruction.strip()
    if len(instruction) > MAX_OPEN_INSTRUCTION_LENGTH:
        raise ConfigError(f"Open tabletop instructions can contain at most {MAX_OPEN_INSTRUCTION_LENGTH} characters")
    try:
        digest = sha256(instruction.encode("utf-8")).hexdigest()
    except UnicodeEncodeError as error:
        raise ConfigError("Open tabletop instructions must be valid UTF-8") from error
    return {
        "id": f"open-{digest}",
        "suite": "alphagym",
        "task_id": OPEN_TABLETOP_TASK,
        "split": "open",
        "seed": OPEN_TABLETOP_SEED,
        "scene_id": OPEN_TABLETOP_SCENE,
        "instruction": instruction,
        "instruction_sha256": digest,
    }


def parse_open_case(value: object) -> OpenCase:
    """Verify saved identity and reject undeclared fields before reset."""
    if not isinstance(value, Mapping):
        raise ConfigError("An open tabletop case must be an object")
    case = make_open_case(value.get("instruction"), scene_id=value.get("scene_id"))
    if value != case or type(value.get("seed")) is not int:
        raise ConfigError("Open tabletop case identity differs from its instruction and scene")
    return case


def is_open_tabletop(config: Mapping[str, Any]) -> bool:
    simulator = config.get("simulator")
    return (
        config.get("backend") == "alphagym"
        and isinstance(simulator, Mapping)
        and simulator.get("task") == OPEN_TABLETOP_TASK
    )


def require_benchmark(config: Mapping[str, Any]) -> None:
    if is_open_tabletop(config):
        raise ConfigError("Open Tabletop is an unscored environment. Use the console or rigo play")
