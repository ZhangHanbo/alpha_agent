"""Static, non-executable extension metadata. Keep worker and host protocols independent of the simulator RPC."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, model_validator


CONTRACT = "rigo.plugin/v1"
GROUP = "alpha_agent.plugins.v1"
MAX_WHEEL = 4 << 20
MAX_FRAME = 8 << 20
MAX_REPLY = 128 << 10
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*)+$", max_length=100)]
Name = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$", max_length=128)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=160)]
Option = str | int | float | bool


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Setting(Message):
    """A deliberately small, non-recursive schema usable without running plugin code."""

    type: Literal["string", "integer", "number", "boolean"]
    default: Option
    label: ShortText

    def validate_value(self, value):
        accepted = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}
        if type(value) not in accepted[self.type] or len(str(value)) > 2048:
            raise ValueError(f"Incorrect value for setting {self.label}")
        return value


class TaskCase(Message):
    id: Name
    source_id: Name
    partition: Name
    instruction: Annotated[str, StringConstraints(min_length=1, max_length=4000)] | None = None


class PluginManifest(Message):
    contract: Literal["rigo.plugin/v1"]
    id: Identifier
    kind: Literal["model", "agent", "harness", "task"]
    label: ShortText
    permissions: list[Literal["observation", "images", "inference", "propose"]] = Field(default_factory=list)
    backends: list[Literal["alphagym", "libero", "robocasa", "behavior"]] = Field(min_length=1)
    tools: list[Name] = Field(default_factory=list, max_length=128)
    settings: dict[Name, Setting] = Field(default_factory=dict, max_length=32)
    base_task: Name | None = None
    cases: list[TaskCase] = Field(default_factory=list, max_length=512)

    @model_validator(mode="after")
    def compatible(self):
        if any(len(set(values)) != len(values) for values in (self.permissions, self.backends, self.tools)):
            raise ValueError("Expected unique permissions, environments and tool names")
        if self.kind == "task":
            if not self.base_task or not self.cases or self.permissions or self.settings or self.tools:
                raise ValueError("Task packages require a base task and cases, with no executable permissions")
            if len({case.id for case in self.cases}) != len(self.cases):
                raise ValueError("Task case names must be unique")
        elif self.base_task or self.cases or not {"observation", "propose"} <= set(self.permissions):
            raise ValueError("A decision plugin requires observation and propose permissions, without task overrides")
        if self.kind == "model" and "inference" not in self.permissions:
            raise ValueError("Model adapters require host inference")
        for setting in self.settings.values():
            setting.validate_value(setting.default)
        return self

    def options(self, supplied):
        if not isinstance(supplied, dict) or supplied.keys() - self.settings.keys():
            raise ValueError(f"Unknown settings for {self.id}")
        return {name: field.validate_value(supplied.get(name, field.default)) for name, field in self.settings.items()}


class EnableRequest(Message):
    id: Identifier
    digest: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
    enabled: StrictBool


class PluginWorker(Message):
    directory: str = Field(min_length=1)
    ssh_host: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")] | None = None
    ssh_config: str | None = Field(default=None, min_length=1)
    timeout_s: float = Field(default=60, gt=0, le=600)
    max_inferences: int = Field(default=64, ge=1, le=512)

    @model_validator(mode="after")
    def validate_transport(self):
        if self.ssh_config is not None and not self.ssh_host:
            raise ValueError("An SSH config requires a worker host alias")
        return self
