"""Compatibility dispatch for version 0.1 callers."""

from copy import deepcopy

from jsonschema import Draft202012Validator

from ..core.digest import fingerprint
from ..core.errors import InvalidCall as InvalidCall
from .tools.definitions import REGISTRY
from .execution import ControlExecution


_VALIDATORS = {name: Draft202012Validator(spec.parameters) for name, spec in REGISTRY.items()}


class Dispatcher(ControlExecution):
    """Legacy admission and request caching for version 0.1."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache = {}

    def reset(self, case):
        self._cache.clear()
        return super().reset(case)

    def dispatch(self, call, *, observation_id=None):
        receipt, _ = self._dispatch(call, observation_id=observation_id)
        return receipt

    def _dispatch(self, call, *, observation_id=None, boundary=None):
        def reject(reason):
            return {"status": "rejected", "controls": 0, "reason": reason, "observation_id": self.observation["id"]}

        if self.execution_error is not None:
            boundary = "episode_finished"
        active = boundary is None
        if (
            not isinstance(call, dict)
            or set(call) != {"id", "tool", "args"}
            or not isinstance(call["id"], str)
            or not 0 < len(call["id"]) <= 128
            or not isinstance(call["tool"], str)
            or not isinstance(call["args"], dict)
            or (
                observation_id is not None
                and (not isinstance(observation_id, str) or not 0 < len(observation_id) <= 128)
            )
        ):
            return reject(boundary or "malformed_call"), active
        try:
            signature = fingerprint({"call": call, "observation_id": observation_id})
        except (TypeError, ValueError):
            return reject(boundary or "malformed_call"), active
        request_id, name, args = call["id"], call["tool"], call["args"]
        if request_id in self._cache:
            old_signature, original = self._cache[request_id]
            if signature == old_signature:
                return deepcopy(original), False
            return reject("request_id_conflict"), active
        if not active:
            return reject(boundary), False
        if observation_id is not None and observation_id != self.observation["id"]:
            receipt = reject("stale_observation")
        elif name not in self.allowed:
            receipt = reject("tool_unavailable")
        elif not _VALIDATORS[name].is_valid(args):
            receipt = reject("invalid_arguments")
        else:
            receipt = self.execute_verified(name, args)
        self._cache[request_id] = (signature, deepcopy(receipt))
        return receipt, True
