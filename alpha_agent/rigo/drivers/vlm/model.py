"""Sample vision-language policy responses and replay their log probabilities."""

from dataclasses import asdict
import json

from ...core.jsonio import compact_json as _json
from .parsing import parse_response, prompt_opens_thinking, split_thinking
from .prompt import render_prompt


def eos_token_ids(tokenizer, model=None):
    """Collect ordered EOS token IDs across tokenizer and model generation_config."""
    ids = []

    def add(value):
        if isinstance(value, int) and value not in ids:
            ids.append(value)
        elif isinstance(value, list | tuple):
            for item in value:
                if isinstance(item, int) and item not in ids:
                    ids.append(item)

    add(getattr(tokenizer, "eos_token_id", None))
    generation_config = getattr(model, "generation_config", None)
    add(getattr(generation_config, "eos_token_id", None))
    return tuple(ids)


def primary_eos_token_id(tokenizer, model=None):
    ids = eos_token_ids(tokenizer, model)
    return ids[0] if ids else None


def _placeholder_token_ids(model):
    """Return input-only multimodal placeholder token IDs that should not be generated."""
    config = getattr(model, "config", None)
    ids = []
    for attr in ("image_token_id", "video_token_id"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and value >= 0 and value not in ids:
            ids.append(value)
    return tuple(ids)


def _decode_response(tokenizer, tokens, *, preserve_think=False):
    if not preserve_think:
        return tokenizer.decode(tokens, skip_special_tokens=True)
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    specials = [token for token in getattr(tokenizer, "all_special_tokens", ()) if token not in {"<think>", "</think>"}]
    for special in sorted(specials, key=len, reverse=True):
        raw = raw.replace(special, "")
    return raw


def cuda_devices(torch, device):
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
        self.identity = json.loads(_json(identity or {"config": asdict(config)}))
        self.reset(seed)

    def reset(self, seed=0):
        import torch

        self.generator = torch.Generator(device=self.config.device).manual_seed(seed)
        self.samples = []

    def prompt(self, observation, tools, history):
        return render_prompt(self.config, self.processor, observation, tools, history)

    def act(self, observation, tools, history):
        return self._sample(observation, tools, history)

    def new_episode(self, seed):
        """Share loaded weights with an independent inference RNG and no training store."""
        return VisionPolicy(self.model, self.processor, self.config, seed=seed, identity=self.identity)

    def propose(self, observation, tools, history, *, timeout_s):
        """Return a parsed decision and model text without training tensors or file references."""
        return self._sample(observation, tools, history, response_only=True, timeout_s=timeout_s)

    def _sample(self, observation, tools, history, *, response_only=False, timeout_s=None):
        import torch
        from transformers import GenerationConfig

        rendered, inputs, images = self.prompt(observation, tools, history)
        device = torch.device(self.config.device)
        on_device = {key: value.to(device) for key, value in inputs.items()}
        tokenizer = self.processor.tokenizer
        eos_ids = eos_token_ids(tokenizer, self.model)
        eos_config = list(eos_ids) if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_ids[0] if eos_ids else None)
        suppressed = _placeholder_token_ids(self.model)
        generation = GenerationConfig(
            max_new_tokens=self.config.max_response_tokens,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=eos_config,
            pad_token_id=pad_id,
            suppress_tokens=list(suppressed) if suppressed else None,
            return_dict_in_generate=True,
            output_scores=self.store is not None and not response_only,
            **({"max_time": timeout_s} if timeout_s is not None else {}),
        )
        devices = cuda_devices(torch, device)
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            if device.type == "cuda":
                torch.cuda.set_rng_state(self.generator.get_state(), device=device)
            else:
                torch.random.set_rng_state(self.generator.get_state())
            output = self.model.generate(**on_device, generation_config=generation)
            state = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.random.get_rng_state()
        self.generator.set_state(state)
        prompt_size = inputs["input_ids"].shape[-1]
        tokens = output.sequences[0, prompt_size:]
        opened = prompt_opens_thinking(rendered)
        allow_thinking = self.config.enable_thinking or opened
        response = _decode_response(tokenizer, tokens, preserve_think=allow_thinking)
        thinking, _ = split_thinking(response, prompt_opened_thinking=opened) if allow_thinking else (None, response)
        call = parse_response(
            response,
            len(history),
            allow_thinking=allow_thinking,
            prompt_opened_thinking=opened,
            rigo=bool(observation.get("rigo_context")),
        )
        if response_only:
            return call, response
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
            "stop": "eos" if tokens[-1].item() in eos_ids else "max_response_tokens",
            "sampling": {"temperature": 1.0, "top_k": 0, "top_p": 1.0},
            "response": response,
        }
        if thinking is not None:
            sample["thinking"] = thinking
        self.samples.append(sample)
        return call, sample

    __call__ = act

    def response_logprobs(self, inputs, response_tokens):
        import torch

        device = torch.device(self.config.device)
        values = {
            key: value.clone().to(device) if value.is_inference() else value.to(device) for key, value in inputs.items()
        }
        prefix = values["input_ids"]
        completion = torch.as_tensor(response_tokens, dtype=prefix.dtype, device=device)[None]
        if prefix.shape[0] != 1 or not completion.numel():
            raise ValueError("Replay requires one prompt and at least one response token")
        values["input_ids"] = torch.cat((prefix, completion), dim=-1)
        for key, fill in (("attention_mask", 1), ("token_type_ids", 0), ("mm_token_type_ids", 0)):
            if key in values:
                values[key] = torch.cat((values[key], values[key].new_full(completion.shape, fill)), dim=-1)
        logits = self.model(**values, use_cache=False, logits_to_keep=completion.shape[1] + 1).logits[:, :-1].float()
        suppressed = [token_id for token_id in _placeholder_token_ids(self.model) if token_id < logits.shape[-1]]
        if suppressed:
            logits = logits.clone()
            logits[..., suppressed] = float("-inf")
        return logits.log_softmax(-1).gather(-1, completion.unsqueeze(-1))[0, :, 0]
