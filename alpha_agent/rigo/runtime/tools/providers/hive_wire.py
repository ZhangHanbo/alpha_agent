"""Rigo and SDK loopback transport for legacy OpenPI and HIVE LIBERO."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import re
from urllib.parse import urlsplit

import numpy as np


def loopback_endpoint(endpoint):
    address = urlsplit(endpoint)
    if (
        address.scheme != "ws"
        or address.hostname not in {"127.0.0.1", "::1", "localhost"}
        or not address.port
        or address.username is not None
        or address.password is not None
        or address.path not in {"", "/"}
        or address.query
        or address.fragment
    ):
        raise ValueError("Choose an explicit loopback ws:// policy endpoint and port")
    host = "127.0.0.1" if address.hostname == "localhost" else address.hostname
    return f"ws://{'[::1]' if host == '::1' else host}:{address.port}"


def wire_request(request, metadata):
    """Scope infer/cancel/close identically on HIVE peers predating Trial IDs."""
    if "trial_id" not in request:
        return request
    trial = request["trial_id"]
    skill = request.get("skill_call_id")
    if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in (trial, skill)):
        raise ValueError("Expected valid Trial and skill identifiers")
    if metadata.get("supports_trial_id") is True:
        return request
    # Preserve episode_id for accounting. Length-bounded aliases are unambiguous
    # even when client IDs contain the separator, Unicode, or long common prefixes.
    digest = sha256(json.dumps([trial, skill], separators=(",", ":")).encode()).hexdigest()
    legacy = dict(request)
    del legacy["trial_id"]
    legacy["skill_call_id"] = f"trial:{trial[:180]}:{digest}"
    return legacy


def check_raw_metadata(data, *, legacy=False):
    """Validate a raw v1 pin without loading a model or the optional HIVE package."""
    digest = data.get("checkpoint_sha256") if isinstance(data, dict) else None
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Pin the expected checkpoint SHA-256 before connecting")
    horizon = data.get("execute_horizon")
    if (
        data.get("schema") != "hive.learned/v1"
        or data.get("output_mode") != "raw_chunk"
        or data.get("action_contract") != "libero.normalized_delta7/v1"
        or data.get("control_hz") != 20
        or data.get("observation_hz", 20) != 20
        or data.get("action_dim", 7) != 7
        or type(data.get("predict_horizon")) is not int
        or data["predict_horizon"] != 10
        or type(horizon) is not int
        or not 1 <= horizon <= 5
        or type(data.get("diagnostic")) is not bool
        or type(data.get("supports_trial_id", False)) is not bool
    ):
        raise ValueError("Expected a HIVE raw LIBERO 20 Hz policy with an explicit diagnostic flag")
    # The historical actuator accepted a short, explicitly pinned diagnostic
    # fixture. Never let a real policy omit the version or preprocessing.
    if legacy and data["diagnostic"] and "policy_id" not in data:
        return
    if any(not isinstance(data.get(k), str) or not data[k].strip() for k in ("policy_id", "revision", "preprocess")):
        raise ValueError("Policy identity, revision and preprocessing are required")
    if (
        data.get("output") != "ActionChunk"
        or data.get("availability") != "available"
        or type(data.get("replan_horizon")) is not int
        or not 1 <= data["replan_horizon"] <= horizon
        or data["diagnostic"] != data["policy_id"].startswith("diagnostic.")
    ):
        raise ValueError("Expected an available raw LIBERO policy")
    _check_observations(data)


def _check_observations(data):
    # Legacy actuator workers carry openpi-client only. New v1 fields, when
    # present, must match the RGB orientation emitted by the LIBERO backend.
    if "observations" in data and data["observations"] != ["image", "wrist_image", "state"]:
        raise ValueError("Unexpected LIBERO observation fields")
    if "observation_contract" in data:
        contract = data["observation_contract"]
        if not isinstance(contract, dict) or contract != {
            "cameras": ["image", "wrist_image"],
            "rgb": "uint8",
            "shape": [256, 256, 3],
            "orientation": "libero.rotate180",
            "state_key": "state",
            "state_dim": 8,
        }:
            raise ValueError("Unexpected LIBERO observation contract")
    if data["output_mode"] == "raw_chunk" and (
        data.get("model_horizon", 10) != 10
        or data.get("model_execute_horizon", data["execute_horizon"]) != data["execute_horizon"]
    ):
        raise ValueError("Unexpected LIBERO model horizons")


def _binary(frame):
    if not isinstance(frame, bytes):
        raise ValueError("Policy server returned an invalid binary message")
    return frame


class LocalWebsocketPolicy:
    """One bounded exchange per request, including handshake and stream controls."""

    def __init__(self, endpoint, *, expected_metadata=None):
        self.endpoint = loopback_endpoint(endpoint)
        if expected_metadata is not None and not isinstance(expected_metadata, Mapping):
            raise ValueError("Expected policy server metadata must be a mapping")
        self.expected_metadata = json.loads(json.dumps(dict(expected_metadata or {}), allow_nan=False))
        self._identity = None

    def _handshake(self, metadata):
        if not isinstance(metadata, dict) or any(
            key not in metadata or metadata[key] != value for key, value in self.expected_metadata.items()
        ):
            raise ValueError("Policy server metadata does not match")
        if metadata.get("diagnostic") and self.expected_metadata.get("diagnostic") is not True:
            raise ValueError("Synthetic policy requires explicit diagnostic mode")
        if metadata.get("output_mode") == "raw_chunk":
            check_raw_metadata(metadata, legacy=True)
        elif metadata.get("schema") == "hive.learned/v1":
            # Keep HIVE's older server-side, one-step LIBERO broker.
            if (
                metadata.get("output_mode") != "step"
                or metadata.get("action_contract") != "libero.normalized_delta7/v1"
                or metadata.get("control_hz") != 20
                or metadata.get("observation_hz", 20) != 20
                or metadata.get("action_dim", 7) != 7
                or any(metadata.get(k) != 1 for k in ("predict_horizon", "execute_horizon", "replan_horizon"))
            ):
                raise ValueError("Unsupported HIVE LIBERO step contract")
            _check_observations(metadata)
        if self._identity is not None and metadata != self._identity:
            raise ValueError("Policy server metadata does not match the initial handshake")
        self._identity = deepcopy(metadata)

    def exchange(self, request=None, *, timeout_s):
        if type(timeout_s) not in (int, float) or not isfinite(timeout_s) or timeout_s <= 0:
            raise TimeoutError("Policy deadline expired")
        try:
            from openpi_client import msgpack_numpy
            from websockets.asyncio.client import connect
        except ImportError as error:
            raise RuntimeError("Local HIVE policy needs the pinned openpi-client and websockets>=15") from error

        async def exchange():
            async with asyncio.timeout(timeout_s):
                async with connect(
                    self.endpoint,
                    proxy=None,
                    compression=None,
                    max_size=262144,
                    open_timeout=timeout_s,
                    close_timeout=min(timeout_s, 0.25),
                ) as connection:
                    metadata = msgpack_numpy.unpackb(_binary(await connection.recv()))
                    self._handshake(metadata)
                    if request is None:
                        return metadata, None
                    payload = msgpack_numpy.packb(wire_request(request, metadata))
                    if not isinstance(payload, bytes):
                        raise ValueError("Expected a binary HIVE request")
                    await connection.send(payload)
                    return metadata, msgpack_numpy.unpackb(_binary(await connection.recv()))

        return asyncio.run(exchange())

    def infer(self, observation, *, timeout_s):
        metadata, prediction = self.exchange(observation, timeout_s=timeout_s)
        if not isinstance(prediction, dict):
            raise ValueError("Expected a policy result mapping")
        if metadata.get("output_mode") == "raw_chunk":
            actions = np.asarray(prediction.get("actions"))
            if actions.shape != (10, 7) or actions.dtype.kind != "f" or not np.isfinite(actions).all():
                raise ValueError("Raw LIBERO prediction must contain ten finite floating-point controls")
            prediction["execute_horizon"] = metadata["execute_horizon"]
        elif metadata.get("schema") == "hive.learned/v1":
            if np.asarray(prediction.get("actions")).shape not in {(7,), (1, 7)}:
                raise ValueError("Expected one LIBERO action from a step endpoint")
            prediction["execute_horizon"] = 1
        return prediction
