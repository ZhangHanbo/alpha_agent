"""Resolve named model profiles and own the console or campaign SSH forwards."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..core.errors import ConfigError
from .config import local_settings


Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Stage = Literal["base", "sft", "grpo"]


class ModelServer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    transport: Literal["ssh", "forward"] = "ssh"
    ssh_host: str | None = None
    remote_port: int = Field(default=8780, ge=1, le=65535)
    forwarded_port: int = Field(default=18780, ge=1, le=65535)
    token_env: str = Field(default="RIGO_MODEL_TOKEN", pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    connect_timeout_s: float = Field(default=8.0, gt=0, le=60)
    request_timeout_s: float = Field(default=120.0, gt=0, le=600)


class LocalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    method: Literal["model"]
    label: str = Field(min_length=1, max_length=120)
    stage: Stage = "base"
    model: dict[str, Any] | None = None
    baseline: str | None = None
    checkpoint: str | None = None


class SSHModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    method: Literal["remote_model"]
    label: str = Field(min_length=1, max_length=120)
    stage: Stage = "base"
    server: Name
    model_id: Name
    expected_model_sha256: Digest


class ModelSettings(BaseModel):
    model_servers: dict[Name, ModelServer] = Field(default_factory=dict)
    model_profiles: dict[Name, Annotated[LocalModel | SSHModel, Field(discriminator="method")]] = Field(
        default_factory=dict
    )


class ModelUnavailable(RuntimeError):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass(frozen=True)
class PreparedModel:
    client: Any
    profile: SSHModel
    identity: dict[str, Any]

    @contextmanager
    def driver(self, episode, *, deadline=None, cancelled=None):
        from ..drivers.vlm.remote import RemoteDriver

        session, bundle = episode.session, episode.bundle
        bundle.update_provenance({"remote_model": self.identity})
        remote = RemoteDriver(
            self.client,
            self.profile.model_id,
            self.profile.expected_model_sha256,
            episode_id=uuid4().hex,
            deadline=deadline or (lambda: monotonic() + session.budgets["wall_s"]),
            cancelled=cancelled or (lambda: False),
            record=lambda value: bundle.append_agent_record("remote.jsonl", value),
        )
        try:
            yield remote
        finally:
            remote.close()


class ModelProfiles:
    """Map portable profile IDs to local assets or an authenticated loopback service."""

    def __init__(self, local=None):
        values, path = local_settings(local)
        self.local_path: Path | None = path
        self._base = path.parent if path is not None else Path.cwd()
        self._settings = ModelSettings.model_validate(values)
        self._forwards: dict[str, tuple[str, ExitStack]] = {}
        self._status: dict[str, tuple[str, str | None]] = {}
        self._lock = Lock()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            for _, forward in self._forwards.values():
                forward.close()
            self._forwards.clear()

    def _profile(self, name, method=None):
        if not isinstance(name, str) or name not in self._settings.model_profiles:
            raise ConfigError("Choose a configured model profile")
        profile = self._settings.model_profiles[name]
        if method is not None and profile.method != method:
            raise ConfigError("The model profile is unavailable for this method")
        return profile

    def policy(self, profile_id, method):
        self._profile(profile_id, method)
        return {"kind": method, "profile": profile_id}

    def resolved_config(self, config):
        policy = config.get("policy", {})
        if policy.get("kind") != "model" or not (name := policy.get("profile")):
            return config
        profile = self._profile(name, "model")
        if not isinstance(profile, LocalModel):
            raise ConfigError("Choose a local model profile")
        settings = profile.model_dump(exclude={"label", "stage", "method"}, exclude_none=True)
        if policy.get("checkpoint"):
            settings["checkpoint"] = policy["checkpoint"]
        if checkpoint := settings.get("checkpoint"):
            settings["checkpoint"] = str((self._base / Path(checkpoint).expanduser()).resolve())
        if model := settings.get("model"):
            source = model.get("source")
            if isinstance(source, str) and (source.startswith((".", "/", "~")) or (self._base / source).exists()):
                model["source"] = str((self._base / Path(source).expanduser()).resolve())
            model["local_files_only"] = True
        elif profile.baseline:
            settings["model"] = {"local_files_only": True}
        return {**config, "policy": {"kind": "model", "profile": name, **settings}}

    def describe(self, name):
        profile = self._profile(name)
        default = ("ready", None) if isinstance(profile, LocalModel) else ("unchecked", None)
        status, detail = self._status.get(name, default)
        if isinstance(profile, LocalModel) and profile.checkpoint:
            path = self._base / Path(profile.checkpoint).expanduser()
            if not (path / "checkpoint.json").is_file():
                status, detail = "unavailable", "The local checkpoint is missing."
        if isinstance(profile, LocalModel) and profile.model:
            source = profile.model.get("source")
            if isinstance(source, str) and source.startswith((".", "/", "~")):
                if not (self._base / Path(source).expanduser()).is_dir():
                    status, detail = "unavailable", "The staged local model is missing."
        return {
            "id": name,
            "label": profile.label,
            "method": profile.method,
            "stage": profile.stage,
            "status": status,
            **({"detail": detail} if detail else {}),
        }

    def catalog(self, *, check=None):
        if check is not None:
            self.check(check)
        return [self.describe(name) for name in sorted(self._settings.model_profiles)]

    def check(self, name):
        profile = self._profile(name)
        if isinstance(profile, SSHModel):
            try:
                self.prepare(name)
            except ModelUnavailable:
                pass
        return self.describe(name)

    def _endpoint(self, key, settings, cancelled):
        from ..interfaces.transports.model.tunnel import open_tunnel

        with self._lock:
            if self._closed:
                raise ModelUnavailable("offline", "The model connections have closed.")
            if existing := self._forwards.get(key):
                return existing[0]
            if settings.transport == "forward":
                return f"http://127.0.0.1:{settings.forwarded_port}"
            if not settings.ssh_host:
                raise ModelUnavailable("unavailable", "Configure an SSH host alias for this model server.")
            owner = ExitStack()
            endpoint = owner.enter_context(
                open_tunnel(
                    settings.ssh_host,
                    settings.forwarded_port,
                    settings.remote_port,
                    settings.connect_timeout_s,
                    cancelled=cancelled,
                )
            )
            self._forwards[key] = endpoint, owner
            return endpoint

    def _discard(self, key):
        with self._lock:
            if item := self._forwards.pop(key, None):
                item[1].close()

    def prepare(self, name, *, cancelled=None):
        from ..contracts.model_service import InferenceCancelled
        from ..interfaces.transports.model.client import RemoteModelClient

        profile = self._profile(name, "remote_model")
        if not isinstance(profile, SSHModel):
            raise ConfigError("Choose an SSH model profile")
        try:
            settings = self._settings.model_servers.get(profile.server)
            if settings is None:
                raise ModelUnavailable("unavailable", "The profile references an unconfigured model server.")
            token = os.environ.get(settings.token_env)
            if not token:
                raise ModelUnavailable("unavailable", f"Set {settings.token_env} to authenticate to the model server.")
            endpoint = self._endpoint(profile.server, settings, cancelled)
            check = RemoteModelClient(endpoint, token=token, timeout_s=settings.connect_timeout_s)
            health = check.health(cancelled=cancelled)
        except InferenceCancelled:
            raise
        except ModelUnavailable as error:
            self._status[name] = error.status, str(error)
            raise
        except (OSError, ValueError, RuntimeError) as error:
            self._discard(profile.server)
            detail = "Could not reach or authenticate to the configured model server."
            self._status[name] = "offline", detail
            raise ModelUnavailable("offline", detail) from error
        advertised = next((item for item in health.models if item.model_id == profile.model_id), None)
        return self._bind(name, profile, settings, endpoint, token, advertised, health)

    def _bind(self, name, profile, settings, endpoint, token, advertised, health):
        from ..interfaces.transports.model.client import RemoteModelClient

        if advertised is None:
            error = ModelUnavailable("unavailable", "The model server does not offer this checkpoint.")
        elif advertised.identity is not None and advertised.identity.fingerprint != profile.expected_model_sha256:
            error = ModelUnavailable("identity_mismatch", "The model server reported a different checkpoint identity.")
        elif health.busy:
            error = ModelUnavailable("busy", "The GPU model service already has an active episode.")
        elif not advertised.ready or advertised.identity is None:
            error = ModelUnavailable("unavailable", "The model server has not verified the staged checkpoint.")
        else:
            self._status[name] = "ready", None
            client = RemoteModelClient(endpoint, token=token, timeout_s=settings.request_timeout_s)
            identity = {"profile": name, "stage": profile.stage, **advertised.identity.model_dump(mode="json")}
            return PreparedModel(client, profile, deepcopy(identity))
        self._status[name] = error.status, str(error)
        raise error
