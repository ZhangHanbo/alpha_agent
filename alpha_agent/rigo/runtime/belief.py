"""Episode-local beliefs derived from observed measurements and public receipts."""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import json
from ..core.validate import finite_real, real_coordinates


def _public_items(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return value
    return {}


def _vector(value, length):
    if isinstance(value, (str, Mapping)) or not hasattr(value, "__iter__"):
        return None
    coordinates = real_coordinates(value, length)
    return list(coordinates) if coordinates is not None else None


class Belief:
    """Store bounded, revision-scoped object and robot evidence."""

    def __init__(self, *, capacity=32):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Belief capacity must be a positive integer")
        self.revision = 0
        self.observation_id = None
        self._stale = False
        self._observations = deque(maxlen=capacity)
        self._claims = deque(maxlen=capacity)
        self._held = deque(maxlen=capacity)

    def observe(self, observation):
        observation = _public_items(observation)
        observation_id = observation.get("id", observation.get("observation_id"))
        if not isinstance(observation_id, str):
            return
        stale = observation.get("stale") is True
        if observation_id == self.observation_id:
            if stale and not self._stale:
                self._stale = True
                self.revision += 1
            return
        self.revision += 1
        self.observation_id = observation_id
        self._stale = stale
        measured = {}
        for arm, readings in _public_items(observation.get("robot")).items():
            readings = _public_items(readings)
            pose = _vector(readings.get("ee_pose_wxyz"), 7)
            width = readings.get("gripper_width_m")
            values = {}
            if pose is not None:
                values["ee_pose_wxyz"] = pose
            if finite_real(width):
                values["gripper_width_m"] = float(width)
            if values and isinstance(arm, str):
                measured[arm] = values
        entry = {"observation_id": observation_id, "robot": measured}
        base = _public_items(observation.get("base_pose"))
        if (position := _vector(base.get("position"), 3)) is not None:
            entry["base_pose"] = {"position": position, "frame": base.get("frame")}
            if finite_real(yaw := base.get("yaw_rad")):
                entry["base_pose"]["yaw_rad"] = float(yaw)
        self._observations.append(entry)

    def record(self, receipt, *, call=None, expectations=None):
        receipt = _public_items(receipt)
        call = _public_items(call)
        execution = _public_items(receipt.get("execution"))
        evidence = _public_items(receipt.get("evidence", execution.get("evidence")))
        source = {
            "request_id": receipt.get("request_id", call.get("request_id", call.get("id"))),
            "observation_id": receipt.get("observation_id", self.observation_id),
        }
        additions = self._record_claims(receipt, evidence, source)
        additions += self._record_relations(receipt, call, source, expectations)
        if additions:
            self.revision += 1

    def _record_claims(self, receipt, evidence, source):
        count = 0
        target = evidence.get("target")
        position = _vector(evidence.get("position"), 3)
        if isinstance(target, str) and position is not None:
            self._claims.append(
                {
                    "id": target,
                    "kind": "target",
                    "position_m": position,
                    "frame": evidence.get("frame"),
                    "camera": evidence.get("camera"),
                    "confidence": None,
                    "sources": dict(source),
                }
            )
            count += 1
        for value in evidence.get("detections", ()):
            detection = _public_items(value)
            reference, confidence = detection.get("mask_id"), detection.get("score")
            if isinstance(reference, str):
                self._claims.append(
                    {
                        "id": reference,
                        "kind": "mask",
                        "bounds_px": _vector(detection.get("box"), 4),
                        "confidence": float(confidence) if finite_real(confidence) and 0 <= confidence <= 1 else None,
                        "sources": dict(source),
                    }
                )
                count += 1
        for value in receipt.get("claims", ()):
            claim = _public_items(value)
            item = _public_items(claim.get("value"))
            reference = item.get("id", item.get("target", item.get("mask_id")))
            if not isinstance(reference, str):
                continue
            kind = "mask" if "mask_id" in item else "target"
            confidence = claim.get("confidence")
            self._claims.append(
                {
                    "id": reference,
                    "kind": kind,
                    "position_m": _vector(item.get("position"), 3),
                    "frame": item.get("frame"),
                    "camera": item.get("camera"),
                    "confidence": float(confidence) if finite_real(confidence) and 0 <= confidence <= 1 else None,
                    "sources": dict(source),
                }
            )
            count += 1
        return count

    def _record_relations(self, receipt, call, source, expectations=None):
        verification = _public_items(receipt.get("verification"))
        if expectations is None:
            expectations = _public_items(call.get("intent")).get("expectation", ())
        count = 0
        for index, value in enumerate(verification.get("checks", ())):
            check = _public_items(value)
            predicate = check.get("predicate")
            if predicate not in {"held", "released", "base_near", "placement", "fixture_at"}:
                continue
            expected = _public_items(check.get("args"))
            if not expected and index < len(expectations):
                expectation = _public_items(expectations[index])
                if expectation.get("predicate") == predicate:
                    expected = _public_items(expectation.get("args"))
            result = getattr(check.get("result"), "value", check.get("result"))
            if result not in {"met", "violated", "inconclusive"}:
                continue
            if predicate in {"base_near", "placement", "fixture_at"}:
                if result == "met" and expected:
                    self._held.append(
                        {
                            "predicate": predicate,
                            "args": dict(expected),
                            "result": result,
                            "sources": dict(source),
                        }
                    )
                    count += 1
                continue
            arm = expected.get("arm", _public_items(call.get("args")).get("arm"))
            if not isinstance(arm, str):
                continue
            confidence = check.get("confidence")
            self._held.append(
                {
                    "arm": arm,
                    "ref": expected.get("ref"),
                    "predicate": predicate,
                    "result": result,
                    "confidence": float(confidence) if finite_real(confidence) and 0 <= confidence <= 1 else None,
                    "sources": dict(source),
                }
            )
            count += 1
        return count

    def update(self, item):
        value = _public_items(item)
        if "status" in value:
            self.record(value)
        elif "value" in value:
            self.record({"claims": [value], "observation_id": value.get("observation_id", self.observation_id)})
        else:
            self.observe(value)

    def snapshot(self):
        latest = self._observations[-1] if self._observations else {}
        return deepcopy(
            {
                "revision": self.revision,
                "observation_id": self.observation_id,
                "stale": self._stale,
                "objects": [
                    {**claim, "stale": self._stale or claim["sources"]["observation_id"] != self.observation_id}
                    for claim in self._claims
                ],
                "relations": [
                    {**relation, "stale": self._stale or relation["sources"]["observation_id"] != self.observation_id}
                    for relation in self._held
                ],
                "robot": latest.get("robot", {}),
                **({"base_pose": latest["base_pose"]} if "base_pose" in latest else {}),
                "robot_history": list(self._observations),
            }
        )

    def summary(self, token_budget):
        """Return the newest public evidence within a conservative byte budget."""
        if type(token_budget) is not int or token_budget < 0:
            raise ValueError("Belief token budget must be a nonnegative integer")
        snapshot = self.snapshot()
        rows = [
            f"Belief {self.revision}, observation {self.observation_id}" + (" (stale)" if self._stale else ""),
            *(
                [json.dumps({"base_pose": snapshot["base_pose"]}, ensure_ascii=True, separators=(",", ":"))]
                if "base_pose" in snapshot
                else []
            ),
            *(
                json.dumps(item, ensure_ascii=True, separators=(",", ":"))
                for item in [
                    *reversed(snapshot["relations"]),
                    *reversed(snapshot["objects"]),
                    *({"arm": arm, **measurement} for arm, measurement in snapshot["robot"].items()),
                ]
            ),
        ]
        kept = []
        remaining = token_budget
        for row in rows:
            length = len(row.encode("utf-8")) + bool(kept)
            if length <= remaining:
                kept.append(row)
                remaining -= length
        return "\n".join(kept)
