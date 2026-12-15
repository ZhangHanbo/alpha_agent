"""Adapt enabled extension packages to the same verified driver loop as built-in policies."""

from base64 import b64encode
from io import BytesIO
from secrets import token_hex
from time import monotonic

from ...contracts.driver import DriverStep
from ...contracts.model_service import InferenceCancelled
from ...core.digest import fingerprint
from ...recording.bundle import public_value
from ...runtime.drive import run_driver
from .catalog import PluginCatalog as PluginCatalog
from .transport import connect


def plugin_policy(catalog, name, backend, *, settings=None, profile=None, digest=None):
    from ..inference import api_profile_names

    package = catalog.require(name, digest)
    spec = package.spec
    if spec.kind == "task" or backend not in spec.backends:
        raise ValueError(f"Extension {name} is incompatible with this environment")
    if reason := catalog.unavailable(package):
        raise ValueError(reason)
    if "inference" in spec.permissions:
        if not isinstance(profile, str) or profile not in api_profile_names(catalog.local):
            raise ValueError("Select a configured API inference profile")
    elif profile is not None:
        raise ValueError("This plugin does not request inference")
    return {
        "kind": "plugin",
        "plugin": name,
        "digest": package.digest,
        "settings": spec.options({} if settings is None else settings),
        **({"profile": profile} if profile else {}),
    }


def resolve_plugin_policy(config, local=None):
    policy = config.get("policy", {})
    if policy.get("kind") != "plugin":
        return config
    if policy.keys() - {"kind", "plugin", "settings", "profile", "digest"}:
        raise ValueError("Invalid plugin policy fields")
    from ..methods import eligible_tools

    catalog = PluginCatalog(local)
    package = catalog.require(policy.get("plugin"), policy.get("digest"))
    if not eligible_tools(config, package.spec.tools):
        raise ValueError("The tool profile does not provide all tools required by this extension")
    resolved = plugin_policy(
        catalog,
        policy.get("plugin"),
        config["backend"],
        **{k: policy[k] for k in ("settings", "profile", "digest") if k in policy},
    )
    return {**config, "policy": resolved}


def _images(cameras):
    from ...core.images import rgb_image

    result = {}
    for name, camera in list(cameras.items())[:4]:
        if "rgb" not in camera:
            continue
        image = rgb_image(camera["rgb"])
        image.thumbnail((640, 640))
        stream = BytesIO()
        image.save(stream, format="PNG")
        result[name] = {"png": b64encode(stream.getvalue()).decode("ascii"), "size": list(image.size)}
    return result


def _public_view(context, spec) -> dict:
    observation = context["observation"]
    fields = {k: observation[k] for k in ("id", "instruction", "proprio", "robot", "focus_camera") if k in observation}
    if "images" in spec.permissions:
        fields["cameras"] = _images(observation.get("cameras", {}))
    # An omitted or empty tool list grants no calls.
    tools = [tool for tool in context["tools"] if tool["name"] in spec.tools]
    allowed = ("contract", "mode", "state", "embodiment", "budgets", "belief", "last_receipt")
    snapshot = {key: context[key] for key in allowed if key in context}
    view = public_value({**snapshot, "observation": fields, "tools": tools})
    if not isinstance(view, dict):
        raise ValueError("Missing public observation")
    return view


def _step(reply, view, audit):
    if set(reply) != {"op", "call"} or reply["op"] != "step":
        raise ValueError("Expected one plugin decision")
    call = reply["call"]
    if call is not None:
        if not isinstance(call, dict) or not {"tool", "args"} <= call.keys() <= {
            "tool",
            "args",
            "intent",
            "phase",
            "proposal_id",
        }:
            raise ValueError("Invalid plugin proposal")
        if not isinstance(call["args"], dict) or call["tool"] not in [tool["name"] for tool in view["tools"]]:
            raise ValueError("Tool unavailable to this plugin")
    return DriverStep(call, sample={"inferences": audit} if audit else None)


class PluginDriver:
    request_prefix = "plugin"

    def __init__(self, pipe, package, worker, client, deadline, check):
        self.pipe, self.spec, self.worker = pipe, package.spec, worker
        self.client, self.deadline, self.check = client, deadline, check
        self.calls = self.ordinal = 0

    def reset(self, seed):
        # The container is fresh for every episode and was initialized with this seed.
        self.calls = self.ordinal = 0

    def _infer(self, reply, view, deadline):
        if self.client is None or self.calls >= self.worker.max_inferences:
            raise ValueError("Plugin inference is unavailable or its budget is exhausted")
        prompt = reply.get("prompt")
        if set(reply) != {"op", "prompt"} or not isinstance(prompt, str) or not 0 < len(prompt) <= 32768:
            raise ValueError("Expected a bounded plain-text inference request")
        self.calls += 1
        content: list[dict] = [{"type": "text", "text": prompt}]
        if self.client.profile.images:
            content.extend(
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + camera["png"]}}
                for camera in view["observation"].get("cameras", {}).values()
            )
        try:
            with self.client.cancel_when(lambda: self.check() or monotonic() >= deadline):
                response = self.client.complete([{"role": "user", "content": content}])
        except RuntimeError as error:
            self.check()
            if monotonic() >= deadline:
                raise TimeoutError("Extension exceeded its inference deadline") from error
            raise
        return response.text

    def act(self, context, history):
        view = _public_view(context, self.spec)
        deadline = self.deadline()
        start = len(self.client.audit) if self.client else 0
        # Several consecutive calls may share the same observation (for example, camera selection).
        turn = {"ordinal": self.ordinal, "observation_id": view["observation"]["id"], "turn_token": token_hex(16)}
        self.ordinal += 1
        self.pipe.send({"op": "act", **turn, "view": view}, deadline)
        while True:
            reply = self.pipe.receive(deadline)
            if type(reply.get("ordinal")) is not int or any(reply.get(k) != v for k, v in turn.items()):
                raise ValueError("Plugin reply does not match the pending turn and observation")
            reply = {key: value for key, value in reply.items() if key not in turn}
            if reply.get("op") != "infer":
                return _step(reply, view, self.client.audit[start:] if self.client else [])
            self.pipe.send({"op": "inference", **turn, "text": self._infer(reply, view, deadline)}, deadline)


def drive_plugin(episode, config, *, local=None, before_call=None, before_dispatch=None, on_ready=None, cancelled=None):
    from ..inference import api_client

    catalog = PluginCatalog(local)
    policy = config["policy"]
    package = catalog.require(policy["plugin"], policy["digest"])
    worker = catalog.worker
    if worker is None:
        raise ValueError("Configure a Linux plugin worker")
    if package.spec.kind == "task" or config["backend"] not in package.spec.backends:
        raise ValueError("Incompatible extension")
    missing = set(package.spec.tools) - set(episode.session.specs)
    if missing:
        raise ValueError(f"Extension needs missing tools: {sorted(missing)}")
    client = api_client(policy.get("profile"), local) if "inference" in package.spec.permissions else None
    options = package.spec.options(policy.get("settings", {}))
    seed = episode.seed

    def check():
        if episode.operator_stop.is_set() or (cancelled and cancelled()):
            raise InferenceCancelled("Plugin cancelled")
        if episode.session.budgets["wall_s"] <= 0:
            raise TimeoutError("Episode deadline reached during plugin execution")
        return False

    def deadline():
        return monotonic() + min(worker.timeout_s, episode.session.budgets["wall_s"])

    def guard():
        check()
        return before_dispatch() if before_dispatch else True

    provenance = {**package.identity, "settings_sha256": fingerprint(options)}
    if client:
        provenance["inference_sha256"] = fingerprint(client.identity)
    episode.bundle.update_provenance({"extension": provenance})
    check()
    with connect(package, worker, options, seed, check, deadline(), wall_s=episode.session.budgets["wall_s"]) as pipe:
        driver = PluginDriver(pipe, package, worker, client, deadline, check)
        return run_driver(
            episode.session, driver, seed=seed, before_call=before_call, before_dispatch=guard, on_ready=on_ready
        )
