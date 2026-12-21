"""Check trusted adapters against the actual call convention before dispatch."""

from collections.abc import Mapping
from inspect import isasyncgenfunction, iscoroutinefunction, isgeneratorfunction, signature

from .contracts import ContractError, HARNESS_VERSION, HarnessSpec, HarnessSpecV3
from .contracts.harness import require_active_harness


def _bind(function, method, *args, **kwargs):
    if not callable(function) or any(
        check(function) for check in (isasyncgenfunction, iscoroutinefunction, isgeneratorfunction)
    ):
        raise ContractError(f"Expected a synchronous {method}() implementation")
    try:
        shape = signature(function)
        shape.bind(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Incompatible {method}() signature: {exc}") from exc
    return shape


def _description(adapter):
    _bind(getattr(adapter, "describe", None), "describe")
    return adapter.describe()


def _check_calls(adapter, *, v2, prepare):
    keywords: dict[str, object] = {"settings": None}
    if v2:
        keywords["experience"] = {}
    methods = ["run_episode"]
    if prepare or hasattr(adapter, "prepare"):
        methods.append("prepare")
    for method in methods:
        options = {**keywords, "artifact": None} if method == "run_episode" else keywords
        shape = _bind(getattr(adapter, method, None), method, None, None, None, **options)
        if not v2 and "experience" in shape.parameters:
            raise ContractError("The v1 harness protocol does not supply experience")


def valid_label(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def hosted_description(adapter, name, version):
    require_active_harness(name)
    info = _description(adapter)
    if not isinstance(info, dict):
        raise ContractError("A v1 harness must return a dict from describe(), not a v2 HarnessSpec")
    expected = {"kind": name, "name": name, "version": version, "contract": HARNESS_VERSION}
    if any(key in info and info[key] != value for key, value in expected.items()):
        raise ContractError("v1 harness kind, contract or version does not match the registration")
    _check_calls(adapter, v2=False, prepare=info.get("supports_development", False))
    return info


def check_model(model):
    if not isinstance(model.identity, Mapping) or not model.identity:
        raise ContractError("Expected a model identity mapping")
    _bind(model.preflight, "preflight")
    _bind(model.complete, "complete", [], tools=None, tool_choice=None)


def checked_harness(factory, expected=None):
    _bind(factory, "factory")
    adapter = factory()
    spec = _description(adapter)
    require_active_harness(getattr(spec, "name", None))
    if isinstance(spec, HarnessSpecV3):
        if not valid_label(spec.name) or not valid_label(spec.version):
            raise ContractError("Expected a named, versioned HarnessSpecV3")
        if expected is not None and spec != expected:
            raise ContractError("HarnessSpec changed since registration")
        if not valid_label(spec.experience_format) or (
            spec.layout_protocol is not None and not valid_label(spec.layout_protocol)
        ):
            raise ContractError("Expected a named experience_format and optional layout_protocol")
        for field in ("required_tools", "supported_environments"):
            labels = getattr(spec, field)
            if (
                not isinstance(labels, (list, tuple))
                or not all(map(valid_label, labels))
                or len(labels) != len(set(labels))
            ):
                raise ContractError(f"Expected unique names in HarnessSpecV3.{field}")
        for field in (
            "requires_artifact",
            "requires_images",
            "requires_model",
            "requires_program",
            "requires_tool_calls",
            "supports_step",
            "supports_debugging",
            "supports_recovery",
            "supports_continual_learning",
        ):
            if type(getattr(spec, field)) is not bool:
                raise ContractError(f"Expected a boolean HarnessSpecV3.{field}")
        for method in ("run_trial", "prepare", "debug_task"):
            if method != "run_trial" and not hasattr(adapter, method):
                continue
            options = {"artifact": None} if method == "run_trial" else {}
            _bind(getattr(adapter, method, None), method, None, None, None, experience={}, settings={}, **options)
        return adapter, spec
    if not isinstance(spec, HarnessSpec) or not valid_label(spec.name) or not valid_label(spec.version):
        raise ContractError("A v2 harness must return a versioned HarnessSpec from describe()")
    for name in (
        "supports_development",
        "supports_debugging",
        "supports_recovery",
        "supports_continual_learning",
        "revisions_verifiable",
    ):
        if type(getattr(spec, name)) is not bool:
            raise ContractError(f"Expected a boolean HarnessSpec.{name}")
    if expected is not None and spec != expected:
        raise ContractError("HarnessSpec changed since registration")
    _check_calls(adapter, v2=True, prepare=spec.supports_development)
    return adapter, spec
