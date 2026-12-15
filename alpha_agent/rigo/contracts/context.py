"""Cases and public context shared across adapters and drivers."""

from typing import NotRequired, TypedDict


class FaultSpec(TypedDict):
    kind: str
    trigger: dict[str, str | int]
    params: NotRequired[dict]


class Case(TypedDict):
    id: str
    suite: str
    seed: int
    task_id: str | int
    split: str
    faults: NotRequired[list[FaultSpec]]
    initial_state_index: NotRequired[int]


class EmbodimentSpec(TypedDict):
    name: str
    arms: list[str]
    frames: list[str]
    cameras: list[str]
    control_hz: NotRequired[float]
    gripper_width_m: NotRequired[list[float]]
    safe_poses: NotRequired[dict]


class AgentContext(TypedDict):
    contract: str
    observation: dict
    mode: str
    state: str
    embodiment: EmbodimentSpec
    budgets: dict
    belief: str
    tools: list[dict]
    last_receipt: dict | None
