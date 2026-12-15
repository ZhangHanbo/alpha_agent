from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum
import json
from math import isfinite
from typing import Any


CONTRACT_VERSION = "rigo.contract/v1"


class EffectClass(StrEnum):
    NONE = "none"
    SENSE_MOTION = "sense_motion"
    FREE_MOTION = "free_motion"
    CONTACT = "contact"
    IRREVERSIBLE = "irreversible"


class AutonomyMode(StrEnum):
    OBSERVE = "observe"
    SHADOW = "shadow"
    SUPERVISED = "supervised"
    BOUNDED_AUTO = "bounded_auto"
    SIM_UNBOUNDED = "sim_unbounded"


class EmbodimentState(StrEnum):
    READY = "ready"
    EXECUTING = "executing"
    FAULTED = "faulted"
    HALTED = "halted"


class CallPhase(StrEnum):
    PREVIEW = "preview"
    COMMIT = "commit"


class Decision(StrEnum):
    EXECUTE = "execute"
    GATHER = "gather"
    SWITCH = "switch"
    RECOVER = "recover"
    FINISH = "finish"
    ESCALATE = "escalate"


class VerdictDecision(StrEnum):
    ALLOW = "allow"
    MODIFY = "modify"
    ASK = "ask"
    NEEDS_EVIDENCE = "needs_evidence"
    DENY = "deny"


class ReceiptStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    REJECTED = "rejected"
    ABORTED = "aborted"
    UNKNOWN = "unknown"


class PredicateResult(StrEnum):
    MET = "met"
    VIOLATED = "violated"
    INCONCLUSIVE = "inconclusive"


_PREDICATE_ARGS = {
    # Bound by the Classic LIBERO worker, never selectable as a user intent.
    "policy_prefix": ("request_id", "observation_id", "max_controls"),
    "held": ("arm", "ref"),
    "released": ("arm",),
    "at": ("ref", "region", "tol_m"),
    "ee_at": ("arm", "pose", "tol"),
    "visible": ("ref", "camera"),
    "in_contact": ("arm",),
    "gripper_open": ("arm",),
    "gripper_at": ("arm", "width_m", "tol_m"),
    "drawer_at": ("target", "state"),
    "supported": ("ref",),
    "base_near": ("pose", "standoff_m"),
    "placement": ("ref", "destination_ref", "relation"),
    "fixture_at": ("fixture_ref", "state"),
}

_IDENTIFIER = {"type": "string", "minLength": 1, "maxLength": 128}

PREDICATE_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "required": ["predicate", "args"],
            "additionalProperties": False,
            "properties": {
                "predicate": {"const": name},
                "args": {
                    "type": "object",
                    "required": list(keys),
                    "additionalProperties": False,
                    "properties": {key: {} for key in keys},
                },
            },
        }
        for name, keys in _PREDICATE_ARGS.items()
        if name != "policy_prefix"
    ],
}
INTENT_SCHEMA = {
    "type": "object",
    "required": ["decision"],
    "properties": {
        "decision": {"enum": list(Decision)},
        "expectation": {"type": "array", "items": PREDICATE_SCHEMA},
        "note": {"type": "string"},
    },
    "additionalProperties": False,
}
TOOL_CALL_SCHEMA = {
    "type": "object",
    "required": ["request_id", "observation_id", "tool", "args"],
    "properties": {
        "request_id": _IDENTIFIER,
        "observation_id": _IDENTIFIER,
        "tool": _IDENTIFIER,
        "args": {"type": "object"},
        "intent": INTENT_SCHEMA,
        "phase": {"enum": list(CallPhase), "default": CallPhase.COMMIT},
        "proposal_id": _IDENTIFIER,
    },
    "not": {"required": ["phase", "proposal_id"], "properties": {"phase": {"const": CallPhase.PREVIEW}}},
    "additionalProperties": False,
}


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected finite JSON data") from error
    return deepcopy(value)


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - {*required, *optional}:
        raise ValueError("Unexpected or missing contract fields")
    return value


@dataclass(frozen=True)
class Predicate:
    predicate: str
    args: dict

    def __post_init__(self):
        if not isinstance(self.predicate, str) or self.predicate not in _PREDICATE_ARGS:
            raise ValueError("Unknown predicate")
        args = _object(self.args)
        if set(args) != set(_PREDICATE_ARGS[self.predicate]):
            raise ValueError(f"Invalid arguments for {self.predicate}")
        object.__setattr__(self, "args", args)

    @classmethod
    def from_dict(cls, value):
        return cls(**_fields(value, ("predicate", "args")))

    @classmethod
    def from_bindings(cls, name, bindings):
        keys = _PREDICATE_ARGS[name]
        defaults = {
            "ref": bindings.get("target"),
            "pose": bindings.get("position"),
            "tol": 0.02,
            "tol_m": 0.008 if name == "gripper_at" else None,
        }
        return cls(name, {key: bindings.get(key, defaults.get(key)) for key in keys})

    def to_dict(self):
        return {"predicate": self.predicate, "args": deepcopy(self.args)}


@dataclass(frozen=True)
class ToolIntent:
    decision: Decision
    expectation: tuple[Predicate, ...] = ()
    note: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "decision", Decision(self.decision))
        if not isinstance(self.expectation, list | tuple) or (self.note is not None and not isinstance(self.note, str)):
            raise ValueError("Invalid intent")
        object.__setattr__(
            self,
            "expectation",
            tuple(item if isinstance(item, Predicate) else Predicate.from_dict(item) for item in self.expectation),
        )
        if any(item.predicate == "policy_prefix" for item in self.expectation):
            raise ValueError("Policy prefix checks are assigned by the verified executor")

    @classmethod
    def from_dict(cls, value):
        return cls(**_fields(value, ("decision",), ("expectation", "note")))

    def to_dict(self):
        value = {"decision": self.decision, "expectation": [item.to_dict() for item in self.expectation]}
        if self.note is not None:
            value["note"] = self.note
        return value


@dataclass(frozen=True)
class ToolCall:
    request_id: str
    observation_id: str
    tool: str
    args: dict
    intent: ToolIntent | None = None
    phase: CallPhase = CallPhase.COMMIT
    proposal_id: str | None = None

    def __post_init__(self):
        if not all(_identifier(value) for value in (self.request_id, self.observation_id, self.tool)):
            raise ValueError("Expected request, observation, and tool identifiers")
        object.__setattr__(self, "args", _object(self.args))
        object.__setattr__(self, "phase", CallPhase(self.phase))
        if self.intent is not None and not isinstance(self.intent, ToolIntent):
            object.__setattr__(self, "intent", ToolIntent.from_dict(self.intent))
        if self.proposal_id is not None and (not _identifier(self.proposal_id) or self.phase == CallPhase.PREVIEW):
            raise ValueError("Only commits can name a proposal ID")

    @classmethod
    def from_dict(cls, value):
        fields = _fields(value, ("request_id", "observation_id", "tool", "args"), ("intent", "phase", "proposal_id"))
        if "intent" in fields:
            fields = {**fields, "intent": ToolIntent.from_dict(fields["intent"])}
        if "proposal_id" in fields and fields["proposal_id"] is None:
            raise ValueError("Invalid proposal ID")
        return cls(**fields)

    def to_dict(self):
        value = {
            "request_id": self.request_id,
            "observation_id": self.observation_id,
            "tool": self.tool,
            "args": deepcopy(self.args),
            "phase": self.phase,
        }
        if self.intent is not None:
            value["intent"] = self.intent.to_dict()
        if self.proposal_id is not None:
            value["proposal_id"] = self.proposal_id
        return value


@dataclass(frozen=True)
class ActionEnvelope:
    max_controls: int | None = None
    max_duration_s: float | None = None
    max_speed_mps: float | None = None
    max_force_n: float | None = None
    abort_conditions: tuple[str, ...] = ()
    stop: str = "hold"

    def __post_init__(self):
        for key, value in self.limits.items():
            expected = (int,) if key == "max_controls" else (int, float)
            try:
                valid = type(value) in expected and isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"Expected a positive {key}")
        if self.stop not in {"hold", "retract", "safe_pose", "estop"}:
            raise ValueError("Unknown envelope stop behavior")
        if not isinstance(self.abort_conditions, list | tuple) or not all(
            isinstance(condition, str) and condition for condition in self.abort_conditions
        ):
            raise ValueError("Invalid abort conditions")
        object.__setattr__(self, "abort_conditions", tuple(self.abort_conditions))

    @property
    def limits(self):
        return {
            key: getattr(self, key)
            for key in (
                "max_controls",
                "max_duration_s",
                "max_speed_mps",
                "max_force_n",
            )
            if getattr(self, key) is not None
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            **_fields(
                value,
                (),
                ("max_controls", "max_duration_s", "max_speed_mps", "max_force_n", "abort_conditions", "stop"),
            )
        )

    def tighten(self, limits):
        proposed = self.from_dict(limits)
        if proposed.limits.keys() != limits.keys():
            raise ValueError("Only envelope limits may be modified")
        return replace(self, **{key: min(self.limits.get(key, value), value) for key, value in proposed.limits.items()})

    def to_dict(self):
        return {**self.limits, "abort_conditions": list(self.abort_conditions), "stop": self.stop}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict = field(default_factory=lambda: {"type": "object"})
    version: int = 1
    returns: dict = field(default_factory=dict)
    group: str = "observation"
    effect: EffectClass = EffectClass.NONE
    provider: str | None = None
    requires: frozenset[str] = frozenset()
    preconditions: tuple[Predicate | str, ...] = ()
    postconditions: tuple[Predicate | str, ...] = ()
    envelope: ActionEnvelope = field(default_factory=ActionEnvelope)
    recovery: str | None = None
    reliability: str | None = None

    def __post_init__(self):
        if not _identifier(self.name) or type(self.version) is not int or self.version < 1:
            raise ValueError("Invalid tool identity")
        object.__setattr__(self, "effect", EffectClass(self.effect))
        object.__setattr__(self, "parameters", _object(self.parameters))
        object.__setattr__(self, "returns", _object(self.returns))
        object.__setattr__(self, "requires", frozenset(self.requires))
        for key in ("preconditions", "postconditions"):
            conditions = tuple(
                item
                if isinstance(item, Predicate) or (isinstance(item, str) and item in _PREDICATE_ARGS)
                else Predicate.from_dict(item)
                for item in getattr(self, key)
            )
            object.__setattr__(self, key, conditions)
        if not isinstance(self.envelope, ActionEnvelope):
            object.__setattr__(self, "envelope", ActionEnvelope.from_dict(self.envelope))

    @property
    def schema(self):
        return {"name": self.name, "description": self.description, "parameters": deepcopy(self.parameters)}

    def to_dict(self):
        return {
            **self.schema,
            "version": self.version,
            "returns": deepcopy(self.returns),
            "group": self.group,
            "effect": self.effect,
            "provider": self.provider,
            "requires": sorted(self.requires),
            "preconditions": [item if isinstance(item, str) else item.to_dict() for item in self.preconditions],
            "postconditions": [item if isinstance(item, str) else item.to_dict() for item in self.postconditions],
            "envelope": self.envelope.to_dict(),
            "recovery": self.recovery,
            "reliability": self.reliability,
        }


@dataclass(frozen=True)
class Verdict:
    layer: str
    decision: VerdictDecision
    reason: str = ""
    missing: tuple[str, ...] = ()
    modified: dict | None = None
    advisory: bool = False
    risk: float | None = None
    effect: EffectClass | None = None

    def __post_init__(self):
        object.__setattr__(self, "decision", VerdictDecision(self.decision))
        if self.effect is not None:
            object.__setattr__(self, "effect", EffectClass(self.effect))
        if self.risk is not None and (type(self.risk) not in {int, float} or not 0 <= self.risk <= 1):
            raise ValueError("Risk must be between zero and one")

    def to_dict(self):
        value = {"layer": self.layer, "decision": self.decision}
        if self.reason:
            value["reason"] = self.reason
        if self.missing:
            value["missing"] = list(self.missing)
        if self.modified is not None:
            value["modified"] = deepcopy(self.modified)
        if self.advisory:
            value["advisory"] = True
        if self.risk is not None:
            value["risk"] = self.risk
        if self.effect is not None:
            value["effect"] = self.effect
        return value


@dataclass(frozen=True)
class ExecutionReport:
    controls: int = 0
    duration_s: float = 0.0
    stop: str = "not_executed"
    scale: float | None = None
    interventions: tuple = ()
    evidence: dict | None = None

    def to_dict(self):
        value = {
            "controls": self.controls,
            "duration_s": self.duration_s,
            "stop": self.stop,
            "interventions": deepcopy(list(self.interventions)),
        }
        if self.scale is not None:
            value["scale"] = self.scale
        if self.evidence is not None:
            value["evidence"] = deepcopy(self.evidence)
        return value


@dataclass(frozen=True)
class PredicateCheck:
    predicate: str
    result: PredicateResult
    confidence: float = 0.0
    evidence: tuple[str, ...] = ()

    def to_dict(self):
        return {
            "predicate": self.predicate,
            "result": self.result,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class Verification:
    verdict: PredicateResult = PredicateResult.INCONCLUSIVE
    checks: tuple[PredicateCheck, ...] = ()
    hypotheses: tuple[str, ...] = ()

    def to_dict(self):
        return {
            "verdict": self.verdict,
            "checks": [check.to_dict() for check in self.checks],
            "hypotheses": list(self.hypotheses),
        }


@dataclass(frozen=True)
class Receipt:
    request_id: str | None
    status: ReceiptStatus
    observation_id: str
    verdicts: tuple[Verdict, ...] = ()
    execution: ExecutionReport = field(default_factory=ExecutionReport)
    verification: Verification = field(default_factory=Verification)
    claims: tuple[dict, ...] = ()
    state: EmbodimentState = EmbodimentState.READY
    budgets: dict = field(default_factory=dict)
    reason: str | None = None
    proposal_id: str | None = None
    plan: dict | None = None
    proposal: dict | None = None
    tool_availability: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "status", ReceiptStatus(self.status))
        object.__setattr__(self, "state", EmbodimentState(self.state))
        if self.status == ReceiptStatus.REJECTED and self.execution.controls != 0:
            raise ValueError("A rejected call cannot consume native controls")

    def to_dict(self):
        value = {
            "contract": CONTRACT_VERSION,
            "request_id": self.request_id,
            "status": self.status,
            "observation_id": self.observation_id,
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
            "execution": self.execution.to_dict(),
            "verification": self.verification.to_dict(),
            "claims": deepcopy(list(self.claims)),
            "state": self.state,
            "budgets": dict(self.budgets),
        }
        for key in ("reason", "proposal_id", "plan", "proposal", "tool_availability"):
            if getattr(self, key) is not None:
                value[key] = deepcopy(getattr(self, key))
        return value


@dataclass(frozen=True)
class TraceTurn:
    context_ref: str | None
    call: ToolCall | None
    decision: Decision
    receipt: Receipt
    belief_revision: int
    decision_source: str = "declared"
    sample: dict | None = None
    timing: dict = field(default_factory=dict)
    observation: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None

    def to_dict(self, *, omit_empty_sample: bool = False) -> dict[str, Any]:
        return {
            "contract": CONTRACT_VERSION,
            "context_ref": self.context_ref,
            **({"observation": self.observation} if self.observation is not None else {}),
            **({"tools": self.tools} if self.tools is not None else {}),
            "call": None if self.call is None else self.call.to_dict(),
            "decision": self.decision,
            "decision_source": self.decision_source,
            "receipt": self.receipt.to_dict(),
            "belief_revision": self.belief_revision,
            **({"sample": self.sample} if not omit_empty_sample else {}),
            "timing": dict(self.timing),
            **({"sample": self.sample} if omit_empty_sample and self.sample is not None else {}),
        }
