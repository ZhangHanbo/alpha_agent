"""Assemble a verified session with its case, perception provider and policy."""

from ..contracts.open_task import is_open_tabletop, parse_open_case
from ..core.digest import fingerprint
from ..core.errors import ConfigError
from ..core.jsonio import read_json
from ..drivers.vlm.prompt import RIGO_AGENT_INSTRUCTIONS
from ..eval import EvaluatorAnnex, FaultAdapter
from ..eval.catalog import native_backend
from ..runtime.session import EpisodeSession
from ..runtime.session.options import PROMPT_VERSION, SessionServices
from ..runtime.tools.bindings import canonical_profile
from ..runtime.tools.providers import segmentation_factory
from ..runtime.tools.reliability import validate_reliability_card
from .policy import session_policy
from .registry import open_perception


_PROMPT_DIGEST = fingerprint({"context": PROMPT_VERSION, "instructions": RIGO_AGENT_INSTRUCTIONS})


def mobile_fault_backend(config):
    simulator = config.get("simulator", {})
    if not simulator.get("mobile_household"):
        return None
    backend = native_backend(config)
    return backend if backend in {"robocasa", "behavior"} else None


def _segmenter(stack, provider):
    if not provider:
        return None
    options = dict(provider)
    kind = options.pop("kind", "sam3")
    if kind == "sam3":
        return open_perception(stack, options)
    return stack.enter_context(segmentation_factory(kind)(options))


def open_session(stack, backend, config, case, **hooks):
    if is_open_tabletop(config):
        case = parse_open_case(case)
        if config.get("fault_matrix"):
            raise ConfigError("Fault schedules are unavailable in Open Tabletop")
    elif config["backend"] == "alphagym" and not config.get("simulator", {}).get("env_id"):
        backend = FaultAdapter(backend, case)
    elif case.get("faults"):
        backend_kind = mobile_fault_backend(config)
        if backend_kind is None:
            raise ConfigError("Frozen mobile faults require a mobile household simulator profile")
        backend = FaultAdapter(backend, case, backend=backend_kind)
    profile = canonical_profile(config.get("tools", {"profile": "manipulation"}))
    provider = profile.get("providers", {}).get("sam3")
    segmenter = _segmenter(stack, provider)
    reliability = {name: read_json(path) for name, path in config.get("reliability", {}).items()}
    for name, card in reliability.items():
        validate_reliability_card(card, tool=name)
    runtime, ceiling = session_policy(config)
    services = SessionServices(
        segmenter=segmenter, annex=EvaluatorAnnex(case), reliability=reliability, prompt_sha256=_PROMPT_DIGEST
    )
    return EpisodeSession(backend, case, tools=profile, services=services, ceiling=ceiling, **runtime, **hooks)
