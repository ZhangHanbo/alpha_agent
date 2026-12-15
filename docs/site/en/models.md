# Connect a model

Use `model.profile` in a portable run. Resolve it through `api_models` in the machine-local file. CaP generates Python from text by default. Enable vision for image input and select a compatible model.

| Transport | Required preparation |
| --- | --- |
| `codex_cli` | Install and sign in to the CLI. Use the configured model and pinned CLI revision. The adapter runs a separate read-only inference process. |
| `vllm` | Start an OpenAI-compatible Chat Completions endpoint and supply its URL and advertised model ID. Record the actual engine separately. |
| `commercial_api` | Confirm the provider's vision and function schemas. Use an environment variable for the credential. |

## Configure a host profile

Replace the illustrative URL, deployment and revision. Never put a key value into a run or a plugin setting. Use `token_parameter` set to `max_completion_tokens` for deployments requiring that field.

```json
{
  "api_models": {
    "commercial-vlm": {
      "transport": "commercial_api",
      "base_url": "https://provider.example.invalid/v1",
      "model": "your-vision-model",
      "revision": "your-pinned-revision",
      "key_env": "RIGO_MODEL_KEY",
      "images": true,
      "tool_calls": true,
      "timeout_s": 120
    }
  }
}
```

## Probe before a campaign

The following code sends model requests and may incur charges. Review which observations may leave the machine first. A preflight checks capabilities, including a synthetic image when enabled. It cannot guarantee later tool selection quality.

```python
from alpha_agent_sdk import Rigo

client = Rigo(local="../rigo.local.json")
config = "examples/quickstart/franka.json"
ready = client.doctor(config, probe_models=True)
if ready.ready:
    result = client.run(config, output="../runs/agent")
    print(result.to_dict())
```

A model plugin adapts host-generated text. A HIVE policy predicts an action chunk. Neither needs direct access to the base model key.

## Bind a reviewed model in Python

Use `client.registry.register_model(name, model)` with a trusted `ModelPort`. Select that name in `ModelConfig.profile` on the same client. Supply a stable identity and implement both preflight and completion. Registration does not edit your local configuration.

See `examples/models/profiles.example.json` for all three transports. Run `python examples/models/describe.py` to list profile names without sending a request.
