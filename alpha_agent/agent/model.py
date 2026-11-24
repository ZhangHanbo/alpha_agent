"""Vision-language policy and immutable per-turn sampling artifacts."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re


QWEN_4B = "Qwen/Qwen3.5-4B"
QWEN_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
POLICY_INTERFACE = "robot-tool-json-v1"
_JSON_FENCE = re.compile(r"```json[ \t]*\r?\n(.*)\r?\n```", re.DOTALL | re.IGNORECASE)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=lambda x: x.tolist())


@dataclass(frozen=True)
class ModelConfig:
    source: str = QWEN_4B
    revision: str | None = QWEN_4B_REVISION
    subfolder: str = ""
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_response_tokens: int = 160
    max_prompt_tokens: int = 8192
    max_pixels: int = 262144
    image_history: int = 2
    camera_limit: int = 2
    receipt_history: int = 12
    local_files_only: bool = False

    @classmethod
    def parse(cls, value=None):
        values = dict(value or {})
        if values.get("source", QWEN_4B) != QWEN_4B:
            values.setdefault("revision", None)
        config = cls(**values)
        if config.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported model dtype {config.dtype}")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.device):
            raise ValueError("The model device must be cpu or a CUDA device")
        subfolder = PurePosixPath(config.subfolder)
        if subfolder.is_absolute() or ".." in subfolder.parts:
            raise ValueError("Model subfolder must stay inside the pinned snapshot")
        for name in ("max_response_tokens", "max_prompt_tokens", "max_pixels", "image_history", "camera_limit", "receipt_history"):
            if type(getattr(config, name)) is not int or getattr(config, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not Path(config.source).is_dir() and not re.fullmatch(r"[0-9a-f]{40}", config.revision or ""):
            raise ValueError("A remote model needs a full checkpoint revision")
        return config


def _rgb_image(rgb):
    import numpy as np
    from PIL import Image

    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Policy RGB images must be nonempty H×W×3 uint8 arrays")
    return Image.fromarray(rgb)


class TraceStore:
    """Content-addressed lossless images and processor tensors in a run directory."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "inputs").mkdir(parents=True, exist_ok=True)

    def _write(self, directory, suffix, data):
        from tempfile import NamedTemporaryFile

        path = self.root / directory / (sha256(data).hexdigest() + suffix)
        if not path.exists():
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(data)
                    stream.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        return path.relative_to(self.root).as_posix()

    def _read(self, relative, directory, suffix):
        if not re.fullmatch(rf"{directory}/[0-9a-f]{{64}}{re.escape(suffix)}", relative):
            raise ValueError(f"Invalid trace artifact path {relative!r}")
        path = self.root / relative
        data = path.read_bytes()
        if sha256(data).hexdigest() != path.stem:
            raise ValueError(f"Trace artifact checksum failed for {relative}")
        return data

    def image(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._write("images", ".png", buffer.getvalue())

    def read_image(self, relative):
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(self._read(relative, "images", ".png"))) as image:
            return np.array(image.convert("RGB"))

    def inputs(self, values):
        from safetensors.torch import save

        tensors = {name: value.detach().cpu().contiguous() for name, value in values.items()}
        return self._write("inputs", ".safetensors", save(tensors))

    def read_inputs(self, relative):
        from safetensors.torch import load

        return load(self._read(relative, "inputs", ".safetensors"))


def parse_response(response, ordinal):
    """Parse one JSON object, optionally wrapped in one complete Markdown fence."""
    def object_from_pairs(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate key")
        return value

    def reject_constant(_):
        raise ValueError("nonfinite number")

    try:
        payload = response.strip()
        fence = _JSON_FENCE.fullmatch(payload)
        if fence is not None:
            payload = fence.group(1)
        value = json.loads(payload, object_pairs_hook=object_from_pairs, parse_constant=reject_constant)
    except (ValueError, AttributeError):
        return response
    if value == {"finish": True} and type(value["finish"]) is bool:
        return None
    if isinstance(value, dict) and set(value) == {"tool", "args"}:
        return {"id": f"turn-{ordinal}", **value}
    return response


def answer_for(call):
    if call is None:
        return '{"finish":true}'
    if not isinstance(call, dict) or not {"tool", "args"} <= call.keys():
        raise ValueError("An SFT target must be a tool call or an explicit finish")
    return _json({key: call[key] for key in ("tool", "args")})


def _history_record(row):
    call = row.get("call")
    if isinstance(call, dict):
        call = {key: call[key] for key in ("tool", "args") if key in call}
    return {"call": call, "receipt": row.get("receipt")}


def _cuda_devices(torch, device):
    device = torch.device(device)
    if device.type != "cuda":
        return []
    return [torch.cuda.current_device() if device.index is None else device.index]


class VisionPolicy:
    def __init__(self, model, processor, config, *, seed=0, store=None, identity=None):
        self.model = model
        self.processor = processor
        self.config = config
        self.store = store
        self.identity = identity or {"config": asdict(config)}
        self.reset(seed)

    def reset(self, seed=0):
        import torch

        self.generator = torch.Generator(device=self.config.device).manual_seed(seed)
        self.samples = []

    def prompt(self, observation, tools, history):
        messages = [{"role": "system", "content": [{"type": "text", "text": (
            'Choose one robot tool and emit one JSON object {"tool":"name","args":{...}}. '
            'Emit {"finish":true} to stop. Use current observations and verified tool receipts. '
            'Available tool schemas\n' + _json(list(tools))
        )}]}]
        content = [{"type": "text", "text": _json({
            "instruction": observation["instruction"],
            "observation_id": observation.get("id"),
            "proprio": observation.get("proprio"),
            "robot": observation.get("robot"),
            "history": [_history_record(row) for row in history[-self.config.receipt_history:]],
        })}]
        previous = [row["observation"] for row in history if "observation" in row]
        recent = [*previous, observation][-self.config.image_history:]
        images = []
        image_keys = []
        for frame in recent:
            cameras = frame.get("cameras", {})
            # focus_view can put a requested camera first while keeping ordering deterministic.
            names = list(cameras)
            priority = frame.get("focus_camera")
            if priority in cameras:
                names.remove(priority)
                names.insert(0, priority)
            for camera in names[:self.config.camera_limit]:
                image = _rgb_image(cameras[camera]["rgb"])
                images.append(image)
                image_keys.append({
                    "observation_id": frame.get("id"), "camera": camera,
                    "width": image.width, "height": image.height,
                    "frame": cameras[camera].get("frame"),
                })
                content.extend((
                    {"type": "text", "text": _json(image_keys[-1])},
                    {"type": "image"},
                ))
        messages.append({"role": "user", "content": content})
        template = getattr(self.processor, "chat_template", "")
        if isinstance(template, dict):
            template = template.get("default", "")
        options = {"enable_thinking": False} if template and "enable_thinking" in template else {}
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **options,
        )
        inputs = self.processor(text=[rendered], images=images or None, return_tensors="pt")
        if inputs["input_ids"].shape[1] > self.config.max_prompt_tokens:
            raise ValueError("Policy prompt exceeds the declared context budget")
        return rendered, dict(inputs), list(zip(image_keys, images, strict=True))

    def act(self, observation, tools, history):
        import torch
        from transformers import GenerationConfig

        rendered, inputs, images = self.prompt(observation, tools, history)
        device = torch.device(self.config.device)
        on_device = {key: value.to(device) for key, value in inputs.items()}
        generation = GenerationConfig(
            max_new_tokens=self.config.max_response_tokens, do_sample=True,
            temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
            bos_token_id=self.processor.tokenizer.bos_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            return_dict_in_generate=True, output_scores=self.store is not None,
        )
        cuda_devices = _cuda_devices(torch, device)
        with torch.inference_mode(), torch.random.fork_rng(devices=cuda_devices):
            if device.type == "cuda":
                torch.cuda.set_rng_state(self.generator.get_state(), device=device)
            else:
                torch.random.set_rng_state(self.generator.get_state())
            output = self.model.generate(**on_device, generation_config=generation)
            state = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.random.get_rng_state()
        self.generator.set_state(state)
        prompt_size = inputs["input_ids"].shape[-1]
        tokens = output.sequences[0, prompt_size:]
        response = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        call = parse_response(response, len(history))
        if self.store is None:
            return call
        sample_scores = torch.stack(output.scores, dim=1)[0].float()
        scores = sample_scores.log_softmax(-1).gather(-1, tokens[:, None])[:, 0]
        if not bool(scores.isfinite().all()):
            raise ValueError("The policy produced nonfinite sampled-token log probabilities")
        sample = {
            "policy": json.loads(_json(self.identity)),
            "prompt": rendered,
            "tools": list(tools),
            "images": [{**key, "path": self.store.image(image)} for key, image in images],
            "inputs": self.store.inputs(inputs),
            "prompt_tokens": inputs["input_ids"][0].tolist(),
            "response_tokens": tokens.tolist(),
            "response_mask": [True] * tokens.numel(),
            "sampled_logprobs": scores.tolist(),
            "stop": "eos" if tokens[-1].item() == generation.eos_token_id else "max_response_tokens",
            "sampling": {"temperature": 1.0, "top_k": 0, "top_p": 1.0},
            "response": response,
        }
        self.samples.append(sample)
        return call, sample

    __call__ = act

    def response_logprobs(self, inputs, response_tokens):
        import torch

        device = torch.device(self.config.device)
        values = {key: value.to(device) for key, value in inputs.items()}
        prefix = values["input_ids"]
        completion = torch.as_tensor(response_tokens, dtype=prefix.dtype, device=device)[None]
        if prefix.shape[0] != 1 or not completion.numel():
            raise ValueError("Replay requires one prompt and at least one response token")
        values["input_ids"] = torch.cat((prefix, completion), dim=-1)
        for key, fill in (("attention_mask", 1), ("token_type_ids", 0), ("mm_token_type_ids", 0)):
            if key in values:
                values[key] = torch.cat((values[key], values[key].new_full(completion.shape, fill)), dim=-1)
        logits = self.model(**values, use_cache=False, logits_to_keep=completion.shape[1] + 1).logits[:, :-1].float()
        return logits.log_softmax(-1).gather(-1, completion.unsqueeze(-1))[0, :, 0]


def adapter_dir(checkpoint):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / "checkpoint.json").read_text())
    paths = [name for name in metadata["artifacts"] if name.startswith("adapter/")]
    if metadata["version"] != 1 or "adapter/adapter_model.safetensors" not in paths:
        raise ValueError("Invalid Alpha Agent adapter checkpoint")
    for name in paths:
        path = checkpoint / name
        if path.parent != checkpoint / "adapter" or sha256(path.read_bytes()).hexdigest() != metadata["artifacts"][name]:
            raise ValueError(f"Adapter checkpoint checksum failed for {name}")
    return checkpoint / "adapter", metadata


def load_policy(config=None, checkpoint=None, *, trainable=False, seed=0, store=None):
    """Load a pinned multimodal model and an optional local Alpha Agent LoRA checkpoint."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if checkpoint is not None:
        adapter, metadata = adapter_dir(checkpoint)
        config = metadata["run"]["config"] if config is None else config
    config = config if isinstance(config, ModelConfig) else ModelConfig.parse(config)
    if checkpoint is not None:
        original = metadata["run"]["config"]
        if any(getattr(config, key) != original.get(key, "") for key in ("source", "revision", "subfolder")):
            raise ValueError("Checkpoint requires its original base model and revision")
    if torch.device(config.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The configured vision-language model needs a CUDA runtime")
    options = {"revision": config.revision, "subfolder": config.subfolder, "local_files_only": config.local_files_only}
    processor = AutoProcessor.from_pretrained(config.source, max_pixels=config.max_pixels, **options)
    model = AutoModelForImageTextToText.from_pretrained(
        config.source, dtype=getattr(torch, config.dtype), **options,
    ).to(config.device)
    if checkpoint is not None:
        from peft import PeftModel

        checkpoint = Path(checkpoint)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model

        devices = _cuda_devices(torch, config.device)
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            model = get_peft_model(model, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0, target_modules=["q_proj", "v_proj"],
                bias="none", task_type="CAUSAL_LM",
            ))
    from importlib.metadata import version

    identity = {
        "model": {"source": config.source, "revision": config.revision, "subfolder": config.subfolder},
        "processor": type(processor).__name__, "policy_interface": POLICY_INTERFACE,
        "runtime": {name: version(name) for name in ("torch", "transformers")},
        "config": asdict(config),
    }
    if checkpoint is not None:
        identity["checkpoint"] = sha256((checkpoint / "checkpoint.json").read_bytes()).hexdigest()
    return VisionPolicy(model.eval(), processor, config, seed=seed, store=store, identity=identity)
