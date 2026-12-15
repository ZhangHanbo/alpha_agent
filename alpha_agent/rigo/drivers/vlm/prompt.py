"""Build the exact observation, tool, history, and image prompt for a VLM."""

from ...core.images import rgb_image
from ...core.jsonio import compact_json as _json


RIGO_AGENT_INSTRUCTIONS = (
    "Declare intent with decision execute, gather, switch, or recover. "
    "For contact actions include an expectation list with predicate and args. "
    "Motion can use phase preview and a subsequent commit with proposal_id. "
    'Emit {"escalate":true} to end the turn at a safe state. '
)


def _history_record(row):
    call = row.get("call")
    if isinstance(call, dict):
        call = {key: call[key] for key in ("tool", "args", "intent", "phase", "proposal_id") if key in call}
    return {"call": call, "receipt": row.get("receipt")}


def render_prompt(config, processor, observation, tools, history):
    rigo = observation.get("rigo_context")
    instruction = (
        'Choose one robot tool and emit one JSON object {"tool":"name","args":{...}}. '
        'Emit {"finish":true} to stop. Use current observations and verified tool receipts. '
    )
    if rigo:
        instruction += RIGO_AGENT_INSTRUCTIONS
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": (instruction + "Available tool schemas\n" + _json(list(tools)))}],
        }
    ]
    content = [
        {
            "type": "text",
            "text": _json(
                {
                    "instruction": observation["instruction"],
                    "observation_id": observation.get("id"),
                    "proprio": observation.get("proprio"),
                    "robot": observation.get("robot"),
                    "history": [_history_record(row) for row in history[-config.receipt_history :]],
                    **({"rigo_context": rigo} if rigo else {}),
                }
            ),
        }
    ]
    previous = [row["observation"] for row in history if "observation" in row]
    recent = [*previous, observation][-config.image_history :]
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
        for camera in names[: config.camera_limit]:
            image = rgb_image(cameras[camera]["rgb"])
            images.append(image)
            image_keys.append(
                {
                    "observation_id": frame.get("id"),
                    "camera": camera,
                    "width": image.width,
                    "height": image.height,
                    "frame": cameras[camera].get("frame"),
                }
            )
            content.extend(
                (
                    {"type": "text", "text": _json(image_keys[-1])},
                    {"type": "image"},
                )
            )
    messages.append({"role": "user", "content": content})
    template = getattr(processor, "chat_template", "")
    if isinstance(template, dict):
        template = template.get("default", "")
    options = {"enable_thinking": config.enable_thinking} if template and "enable_thinking" in template else {}
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )
    inputs = processor(text=[rendered], images=images or None, return_tensors="pt")
    if inputs["input_ids"].shape[1] > config.max_prompt_tokens:
        raise ValueError("Policy prompt exceeds the declared context budget")
    return rendered, dict(inputs), list(zip(image_keys, images, strict=True))
