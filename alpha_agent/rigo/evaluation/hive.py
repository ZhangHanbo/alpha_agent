"""AlphaGym's public Dual Franka policy callable backed by a local HIVE step service."""

from __future__ import annotations

import json
from math import isfinite
import os
from pathlib import Path
from uuid import uuid4

from ..runtime.tools.providers.hive_wire import loopback_endpoint


class _FrankaPolicy:
    """Discard in-flight responses on close. Only reset may start a new stream."""

    def __init__(self, endpoint, *, expected, timeout_s):
        from hive.data.spec import DUAL_FRANKA
        from hive.wire import RemotePolicy

        self._client = RemotePolicy(endpoint, expected=expected, dataset=DUAL_FRANKA, timeout_s=timeout_s)
        self._episode = None
        self._step = 0

    @property
    def identity(self) -> dict:
        return self._client.identity

    def reset(self):
        if self._episode is not None:
            self.close()
        self._client.reset()
        self._episode, self._step = uuid4().hex, 0

    def __call__(self, sensors, info, spec):
        from hive.eval.envs.dual_franka import ACTION_CONTRACT, policy_observation

        if self._episode is None:
            raise RuntimeError("Call reset before starting a Franka episode")
        if (spec.contract, spec.shape, spec.frame) != (ACTION_CONTRACT, (18,), "joint"):
            raise ValueError("HIVE requires the native Dual Franka 18D joint position contract")
        episode = self._episode
        request = {**policy_observation(sensors), "episode_id": episode, "control_step": self._step}
        try:
            prediction = self._client.infer(request)
            if self._episode != episode:
                raise RuntimeError("Cancelled HIVE episode")
            action = spec.prepare(prediction["actions"].reshape(18))
            self._step += 1
            return action
        except BaseException:
            self.close()
            raise

    def close(self):
        self._episode = None
        self._client.close()


def franka_settings():
    """Check local dependencies and the optional pin without opening a socket."""
    url = os.environ.get("RIGO_HIVE_FRANKA_URL")
    if not url:
        raise ValueError("Set RIGO_HIVE_FRANKA_URL to a loopback ws:// endpoint")
    endpoint = loopback_endpoint(url)
    try:
        timeout_s = float(os.environ.get("RIGO_HIVE_FRANKA_TIMEOUT_S", "30"))
    except ValueError as error:
        raise ValueError("RIGO_HIVE_FRANKA_TIMEOUT_S must be a positive finite number") from error
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("RIGO_HIVE_FRANKA_TIMEOUT_S must be a positive finite number")
    try:
        from hive.data.spec import DUAL_FRANKA
        from hive.eval.envs.dual_franka import ACTION_CONTRACT, policy_observation
        from hive.wire import RemotePolicy, policy_identity, sensor_contract
        from openpi_client import msgpack_numpy
        from websockets.version import version
        from websockets.sync.client import connect
    except ImportError as error:
        raise ValueError("hive_franka requires hive.wire, openpi-client and websockets>=15") from error
    if int(version.split(".")[0]) < 15 or not all(
        callable(item)
        for item in (RemotePolicy, policy_observation, connect, msgpack_numpy.packb, msgpack_numpy.unpackb)
    ):
        raise ValueError("hive_franka requires hive.wire, openpi-client and websockets>=15")
    sensors = sensor_contract(ACTION_CONTRACT, DUAL_FRANKA)
    if (sensors["action_dim"], sensors["observation_hz"], DUAL_FRANKA.state_dim) != (18, 20, 16):
        raise ValueError("Expected Dual Franka state16 and joint18 at 20 Hz")
    expected = None
    if pin := os.environ.get("RIGO_HIVE_FRANKA_METADATA"):
        try:
            expected = policy_identity(
                json.loads(Path(pin).expanduser().read_text(encoding="utf-8")), dataset=DUAL_FRANKA
            )
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid RIGO_HIVE_FRANKA_METADATA: {error}") from error
    return {"endpoint": endpoint, "expected": expected, "timeout_s": timeout_s}


def franka_policy():
    """Pin the first handshake and optionally verify a trusted hive describe JSON."""
    return _FrankaPolicy(**franka_settings())
