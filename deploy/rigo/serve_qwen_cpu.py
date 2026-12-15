#!/usr/bin/env python3
"""Run a loopback-only OpenAI-compatible CPU fallback for a pre-staged Qwen3.5-4B.

On the Linux inference host, use an environment with torch, pillow and transformers >=5.5.
Run python serve_qwen_cpu.py --weights /path/to/staged/snapshot. Forward the loopback
port through SSH to the Rigo host. Record the serving engine as transformers_cpu_bf16.
"""

import argparse
import base64
import hashlib
import io
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import time
import sys
from uuid import uuid4

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SHARDS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}


def verify_snapshot(snapshot):
    for name, digest in SHARDS.items():
        with (snapshot / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Mismatch for {name} at {REVISION}")
    source = snapshot.parent / "source.json"
    if source.is_file():
        records = json.loads(source.read_text())
        if records.get("sha") != REVISION or records.get("id") != MODEL:
            raise ValueError("The sibling source.json does not identify the pinned model revision")
        for row in records["siblings"]:
            name = row["rfilename"]
            if name in {".gitattributes", "README.md", "LICENSE", *SHARDS}:
                continue
            if Path(name).name != name:
                raise ValueError("Invalid snapshot metadata")
            data = (snapshot / name).read_bytes()
            if "lfs" in row:
                matched = hashlib.sha256(data).hexdigest() == row["lfs"]["sha256"]
            else:
                header = b"blob " + str(len(data)).encode() + bytes([0])
                matched = hashlib.sha1(header + data).hexdigest() == row["blobId"]
            if not matched:
                raise ValueError(f"Metadata mismatch for {name}")


def image_block(block):
    from PIL import Image

    if block["type"] != "image_url":
        if block["type"] != "text":
            raise ValueError("Unsupported modality")
        return {"type": "text", "text": block["text"]}
    prefix, _, payload = block["image_url"]["url"].partition(",")
    if prefix not in ("data:image/jpeg;base64", "data:image/png;base64"):
        raise ValueError("Inline JPEG/PNG images only")
    image = Image.open(io.BytesIO(base64.b64decode(payload, validate=True)))
    if image.width * image.height > 2048 * 2048:
        raise ValueError("Image is too large")
    return {"type": "image", "image": image.convert("RGB")}


def prepare(body, processor):
    messages = []
    if body.get("tools"):
        schema = [tool["function"] for tool in body["tools"]]
        directive = (
            "You are a function calling assistant. Return exactly one JSON object of the form "
            '{"name":"function_name","arguments":{}} with arguments matching the chosen function. '
            "Output no markdown, reasoning or explanation. Available functions: "
            + json.dumps(schema, separators=(",", ":"))
        )
        messages.append({"role": "system", "content": directive})
    for item in body["messages"]:
        role, content = item["role"], item["content"]
        if role == "system" and messages and messages[0]["role"] == "system":
            messages[0]["content"] += "\n" + content
        else:
            if isinstance(content, list):
                content = [image_block(x) for x in content]
            messages.append({"role": role, "content": content})
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )


def completion(body, model, processor):
    import torch

    if body["model"] != MODEL:
        raise ValueError("Unknown model")
    start = time.monotonic()
    inputs = prepare(body, processor)
    n = inputs["input_ids"].shape[-1]
    if n > 32768:
        raise ValueError("Input too long")
    with torch.inference_mode():
        sequence = model.generate(
            **inputs,
            max_new_tokens=min(int(body.get("max_tokens", 256)), 512),
            do_sample=False,
            use_cache=True,
        )[0, n:]
    text = processor.decode(sequence, skip_special_tokens=True).strip()
    message = {"role": "assistant", "content": text}
    reason = "stop"
    if body.get("tools"):
        try:
            candidate = json.loads(re.sub(r"^" + chr(96) * 3 + r"(json)?\s*|\s*" + chr(96) * 3 + "$", "", text))
            if not isinstance(candidate["name"], str) or not isinstance(candidate["arguments"], dict):
                raise ValueError("Malformed tool proposal")
            fn = {"name": candidate["name"], "arguments": json.dumps(candidate["arguments"], allow_nan=False)}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": uuid4().hex, "type": "function", "function": fn}],
            }
            reason = "tool_calls"
        except (ValueError, KeyError, TypeError):
            pass
    count = len(sequence)
    print("inference", round(time.monotonic() - start, 2), "seconds", n, "input", count, "output", reason, flush=True)
    return {
        "model": MODEL,
        "id": uuid4().hex,
        "created": int(time.time()),
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        "usage": {"prompt_tokens": n, "completion_tokens": count, "total_tokens": n + count},
    }


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, value):
        payload = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/v1/models":
            self.respond(200, {"data": [{"id": MODEL, "revision": REVISION, "engine": "transformers_cpu_bf16"}]})
        else:
            self.respond(404, {})

    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            if self.path != "/v1/chat/completions" or not 0 < length <= 12 << 20:
                return self.respond(400, {})
            return self.respond(
                200, completion(json.loads(self.rfile.read(length)), self.server.model, self.server.processor)
            )
        except Exception as exc:
            print("inference error", type(exc).__name__, file=sys.stderr, flush=True)
            self.respond(500, {"error": "local model inference failed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18751)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Serve on the Linux inference host")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    verify_snapshot(args.weights)
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True, trust_remote_code=False)
        server.model = AutoModelForImageTextToText.from_pretrained(
            args.weights,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        print("model ready", MODEL, REVISION, server.model.device, server.model.dtype, "port", args.port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
