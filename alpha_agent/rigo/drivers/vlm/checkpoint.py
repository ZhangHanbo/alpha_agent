"""Load a pinned VLM and verify immutable LoRA checkpoint provenance."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ...contracts.model_service import ModelIdentity, PromptLimits
from ...core.digest import file_sha256, fingerprint
from ...core.jsonio import compact_json as _json, read_json
from .config import ModelConfig, POLICY_INTERFACE
from .model import VisionPolicy, cuda_devices


def adapter_dir(checkpoint):
    checkpoint = Path(checkpoint)
    metadata = read_json(checkpoint / "checkpoint.json")
    paths = [name for name in metadata["artifacts"] if name.startswith("adapter/")]
    if metadata["version"] != 1 or "adapter/adapter_model.safetensors" not in paths:
        raise ValueError("Invalid Alpha Agent adapter checkpoint")
    for name in paths:
        path = checkpoint / name
        if path.parent != checkpoint / "adapter" or file_sha256(path) != metadata["artifacts"][name]:
            raise ValueError(f"Adapter checkpoint checksum failed for {name}")
    return checkpoint / "adapter", metadata


def _configure_max_pixels(processor, max_pixels):
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return
    size = getattr(image_processor, "size", None)
    if isinstance(size, dict) and "longest_edge" in size:
        updated = dict(size)
        updated["longest_edge"] = max_pixels
        if "shortest_edge" in updated and updated["shortest_edge"] > max_pixels:
            updated["shortest_edge"] = max_pixels
        image_processor.size = updated
    elif hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = max_pixels


def _enable_checkpointing(model):
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _validate_checkpoint_base(config, metadata):
    original = metadata["run"]["config"]
    if any(getattr(config, key) != original.get(key, "") for key in ("source", "revision", "subfolder")):
        raise ValueError("Checkpoint requires its original base model and revision")


def load_policy(config=None, checkpoint=None, *, trainable=False, seed=0, store=None):
    """Load a pinned multimodal model and an optional local Alpha Agent LoRA checkpoint."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if checkpoint is not None:
        adapter, metadata = adapter_dir(checkpoint)
        config = metadata["run"]["config"] if config is None else config
    config = config if isinstance(config, ModelConfig) else ModelConfig.parse(config)
    if checkpoint is not None:
        _validate_checkpoint_base(config, metadata)
    if torch.device(config.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The configured vision-language model needs a CUDA runtime")
    options = {
        "revision": config.revision,
        "subfolder": config.subfolder,
        "local_files_only": config.local_files_only,
        "trust_remote_code": config.trust_remote_code,
    }
    processor = AutoProcessor.from_pretrained(config.source, **options)
    _configure_max_pixels(processor, config.max_pixels)
    model_options = dict(options)
    if config.attn_implementation is not None:
        model_options["attn_implementation"] = config.attn_implementation
    model = AutoModelForImageTextToText.from_pretrained(
        config.source,
        dtype=getattr(torch, config.dtype),
        **model_options,
    ).to(config.device)
    if checkpoint is not None:
        from peft import PeftModel

        checkpoint = Path(checkpoint)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model

        devices = cuda_devices(torch, config.device)
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            model = get_peft_model(
                model,
                LoraConfig(
                    r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=list(config.lora_target_modules),
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
    if trainable and config.gradient_checkpointing:
        _enable_checkpointing(model)
    from importlib.metadata import version

    identity = {
        "model": {"source": config.source, "revision": config.revision, "subfolder": config.subfolder},
        "processor": type(processor).__name__,
        "policy_interface": POLICY_INTERFACE,
        "runtime": {name: version(name) for name in ("torch", "transformers")},
        "config": json.loads(_json(asdict(config))),
    }
    if checkpoint is not None:
        identity["checkpoint"] = file_sha256(checkpoint / "checkpoint.json")
    return VisionPolicy(model.eval(), processor, config, seed=seed, store=store, identity=identity)


@dataclass(frozen=True)
class ServedModel:
    policy: VisionPolicy
    identity: ModelIdentity
    prompt_limits: PromptLimits

    def new_episode(self, seed: int) -> VisionPolicy:
        return self.policy.new_episode(seed)


@dataclass(frozen=True)
class ModelDescriptor:
    identity: ModelIdentity
    prompt_limits: PromptLimits


def _check_staged_weights(snapshot: Path) -> None:
    if not (snapshot / "config.json").is_file():
        raise ValueError("The staged base model is missing config.json")
    for weights in ("model.safetensors", "pytorch_model.bin"):
        if (snapshot / weights).is_file():
            return
        index = snapshot / f"{weights}.index.json"
        if index.is_file():
            shards = set(read_json(index)["weight_map"].values())
            if shards and all(Path(name).name == name and (snapshot / name).is_file() for name in shards):
                return
    raise ValueError("The staged base model is missing its weights or weight shards")


def _base_identity(config: ModelConfig, expected: str | None) -> tuple[str | None, str | None]:
    source = Path(config.source)
    if source.is_dir():
        _check_staged_weights(source / config.subfolder)
        files = [path for path in sorted(source.rglob("*")) if path.is_file()]
        if not files:
            raise ValueError("The configured model snapshot is empty")
        digest = fingerprint({path.relative_to(source).as_posix(): file_sha256(path) for path in files})
        if expected is not None and digest != expected:
            raise ValueError("Model snapshot checksum differs from its configured identity")
        return None, digest
    if expected is not None:
        raise ValueError("A base snapshot checksum requires a local model directory")
    from huggingface_hub import snapshot_download

    cached = Path(snapshot_download(config.source, revision=config.revision, local_files_only=True))
    _check_staged_weights(cached / config.subfolder)
    return config.revision, None


def describe_served_model(
    model: dict, checkpoint: Path | None = None, base_sha256: str | None = None
) -> ModelDescriptor:
    """Resolve model evidence without loading a processor, weights, or a GPU runtime."""
    from importlib.metadata import version

    config = ModelConfig.parse({**model, "local_files_only": True})
    revision, snapshot = _base_identity(config, base_sha256)
    limits = PromptLimits(
        image_history=config.image_history, camera_limit=config.camera_limit, receipt_history=config.receipt_history
    )
    adapter_sha = checkpoint_sha = None
    if checkpoint is not None:
        _, metadata = adapter_dir(checkpoint)
        _validate_checkpoint_base(config, metadata)
        adapter_sha = metadata["artifacts"]["adapter/adapter_model.safetensors"]
        checkpoint_sha = file_sha256(checkpoint / "checkpoint.json")
    identity = {
        "base_revision": revision,
        "base_sha256": snapshot,
        "checkpoint_sha256": checkpoint_sha,
        "adapter_sha256": adapter_sha,
        "policy_interface": POLICY_INTERFACE,
        "runtime": {name: version(name) for name in ("torch", "transformers")},
    }
    portable_config = asdict(config)
    if snapshot is not None:
        portable_config["source"] = "local-snapshot"
    digest = fingerprint({**identity, "model_config": portable_config})
    return ModelDescriptor(ModelIdentity(fingerprint=digest, **identity), limits)


def load_served_model(model: dict, checkpoint: Path | None = None, base_sha256: str | None = None) -> ServedModel:
    """Load one configured model and confirm its checkpoint matches the inspected evidence."""
    descriptor = describe_served_model(model, checkpoint, base_sha256)
    actor = load_policy({**model, "local_files_only": True}, checkpoint, trainable=False)
    if actor.identity.get("checkpoint") != descriptor.identity.checkpoint_sha256:
        raise ValueError("Model checkpoint identity changed while loading")
    return ServedModel(actor, descriptor.identity, descriptor.prompt_limits)


def with_checkpoint(config, checkpoint=None):
    """Apply an explicit evaluation checkpoint while keeping policy options."""
    if checkpoint is None:
        return config
    policy = {**config.get("policy", {}), "kind": "model", "checkpoint": str(Path(checkpoint).expanduser().absolute())}
    return {**config, "policy": policy}


def policy_provenance(config, client):
    """Verify local adapter artifacts without initializing the model or CUDA."""
    policy = deepcopy(config.get("policy", {}))
    checkpoint = policy.get("checkpoint")
    if client == "python" and policy.get("kind") == "model" and checkpoint:
        _, metadata = adapter_dir(checkpoint)
        policy["checkpoint_sha256"] = file_sha256(Path(checkpoint) / "checkpoint.json")
        policy["adapter_sha256"] = metadata["artifacts"]["adapter/adapter_model.safetensors"]
        original = metadata["run"]["config"]
        policy["checkpoint_base"] = {key: original.get(key) for key in ("source", "revision", "subfolder")}
    return policy
