# Rigo extensions

An evaluation can use one agent, model adapter or harness and an optional task package. A decision plugin runs in a fresh Linux worker for each episode. The controller owns the simulator, scoring, tool dispatch, credentials and model endpoints. A task package selects existing simulator cases through metadata alone.

**Deployment check, December 14, 2026.** A macOS console ran the four example packages over SSH to a disposable Ubuntu arm64 worker with Docker 29.1.3 and gVisor `release-20261207.4`. The browser enabled the packages and launched three episodes of the Relay task. The agent, harness and model adapter made five successful camera selections in total. The model adapter used a loopback Chat Completions fixture. All three recordings validated. These examples stop after selecting views, so they do not solve Relay. A separate timeout check confirmed that disconnecting the controller removed a busy worker. Repeat the checks below on each deployment.

## Prepare the controller

Use Python 3.11 or 3.12. From the repository root, install the CLI and console.

```bash
uv sync --locked --extra console
source .venv/bin/activate
.venv/bin/rigo plugins --help
```

Follow the [simulation runbook](rigo-v1-runbook.md) to configure AlphaGym. If you have no local file, copy [rigo.local.example.json](../rigo.local.example.json) to `rigo.local.json`. Merge these fields into it and retain your simulator paths.

```json
{
  "plugin_worker": {
    "directory": "~/.config/rigo/plugins",
    "ssh_host": "rigo-linux",
    "timeout_s": 60,
    "max_inferences": 64
  },
  "api_models": {
    "camera-model": {
      "base_url": "http://127.0.0.1:8000/v1",
      "model": "your-served-model-id",
      "key_env": "RIGO_CAMERA_MODEL_KEY",
      "images": false,
      "max_tokens": 2048,
      "timeout_s": 45
    }
  }
}
```

Keep the package directory private. Relative paths resolve from the local file. On macOS, set `ssh_host` to an SSH alias with a verified host key and noninteractive authentication. For an isolated SSH configuration, set `plugin_worker.ssh_config` to a trusted controller file and pass `--ssh-config PATH` to the acceptance check. The console resolves a relative path from the local settings file. The check resolves it from the current directory. On a Linux controller with a local worker, omit `ssh_host` to invoke Docker directly.

Only plugins requesting inference need `api_models`. Replace the example URL and model ID with an OpenAI-compatible Chat Completions endpoint reachable from the controller. Supply the key through the named controller environment variable or omit `key_env` for an endpoint without authentication.

## Deploy a Linux worker

Use a dedicated Linux host with Docker and the gVisor runtime registered as `runsc`. Install the same revision of Rigo on that host. From its repository root, build the image using the [worker Dockerfile](../deploy/plugins/Dockerfile).

```bash
uv sync --locked --no-dev
.venv/bin/rigo plugin-worker --help
docker info --format '{{json .Runtimes}}'
tar -cf - deploy/plugins/Dockerfile deploy/plugins/worker.py sdk/alpha_agent_sdk/__init__.py sdk/alpha_agent_sdk/{contracts,plugins}/*.py \
  | docker build -f deploy/plugins/Dockerfile -t rigo-plugin-worker:v1 -
docker image inspect --format '{{.Id}}' rigo-plugin-worker:v1
```

Check that the runtime list includes `runsc`. Review the image and record its full `sha256:…` ID. Configure the worker account's **noninteractive** environment so `rigo` from `.venv/bin` and `docker` are on `PATH` and `RIGO_PLUGIN_IMAGE` is the approved ID. The launcher requires a local image ID and disables pulls. Pin a new ID deliberately after rebuilding.

From the controller, verify the alias, executable, daemon access and image with the same account used for evaluation.

```bash
ssh -S none -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no \
  -o ClearAllForwardings=yes -- rigo-linux \
  'command -v rigo && rigo plugin-worker --help && docker info --format "{{json .Runtimes}}" && docker image inspect --format "{{.Id}}" "$RIGO_PLUGIN_IMAGE"'
```

Check that the remote executable is the expected virtual environment's `rigo`, its help lists `plugin-worker`, and the image ID matches the approved value. If a previous installation lacks the command, run `uv sync --locked --no-dev --reinstall-package alpha-agent` on the worker or `uv sync --locked --extra console --reinstall-package alpha-agent` on the controller. Repeat the help checks.

Rigo runs `ssh … rigo-linux rigo plugin-worker`. Reserve standard input and output for the protocol. Disable shell banners or startup scripts that write to standard output. The controller streams the wheel to the worker, so no shared directory or remote installation of plugin code is needed.

Run the [worker acceptance check](../scripts/check_plugin_worker.py) from the controller after caching the example build dependencies. The script builds a trusted agent offline and checks that a camera proposal and completion cross the production transport without a model or simulator. A successful exchange verifies connectivity. Verify the approved isolation settings and container teardown separately on the worker.

```bash
uv run --no-sync python scripts/check_plugin_worker.py --ssh-host rigo-linux --timeout 45
```

## Review and enable packages

Build only sources you trust. A build backend executes code on the build machine. For third-party submissions, inspect the prebuilt wheel and review its source and origin separately. The following commands build the [four examples](../examples/plugins) on the controller and inspect each archive.

```bash
for kind in agent model harness task
do
  uv build --wheel --out-dir "$PWD/dist/plugins" "examples/plugins/$kind"
  wheel="dist/plugins/rigo_lab_${kind}-1.0.0-py3-none-any.whl"
  rigo --local rigo.local.json plugins validate "$wheel"
done
```

Check the manifest, permissions, tools and SHA-256 digest before enabling a package. Validation reads metadata without importing the plugin. A digest identifies the bytes you reviewed. It does not authenticate the publisher. Set `AGENT_DIGEST` and `TASK_DIGEST` to the reviewed 64 lowercase hex digits for each package.

```bash
rigo --local rigo.local.json plugins install dist/plugins/rigo_lab_agent-1.0.0-py3-none-any.whl
rigo --local rigo.local.json plugins install dist/plugins/rigo_lab_task-1.0.0-py3-none-any.whl
rigo --local rigo.local.json plugins list
rigo --local rigo.local.json plugins enable lab.agent "$AGENT_DIGEST"
rigo --local rigo.local.json plugins enable lab.task "$TASK_DIGEST"
```

Installation copies the wheel to `<id>.whl`. The catalog enables only the digest recorded for that ID in `enabled.json`. Replacing an existing wheel with different bytes requires a fresh review and enablement.

## Verify an evaluation

```bash
preset=alpha_agent/rigo/configs/alphagym_relay_v2.json
rigo --local rigo.local.json doctor --config "$preset"
rigo --local rigo.local.json eval --config "$preset" \
  --plugin lab.agent --task-plugin lab.task --dry-run
```

`doctor` checks local readiness. Omit `--config` to inspect all presets. A dry run resolves the plan without starting the worker or contacting the model endpoint. Confirm that the plan selects the single development case `relay-example`. Resolve any readiness errors before starting the simulator. If the simulator revision differs, point `alphagym_root` at a checkout of the preset's `source_commit` and rerun `doctor`. Then exercise the full path with a new output directory.

```bash
rigo --local rigo.local.json eval --config "$preset" \
  --plugin lab.agent --task-plugin lab.task --output outputs/plugin-camera
```

Inspect the recorded episode for a `focus_view` call, a `policy_stop` result and extension provenance matching the reviewed digest. The example only selects a camera. Relay success is outside its scope. Verify that the worker container exits after the episode.

To test host inference, install and enable `lab.model` using the same review process. Substitute `--plugin lab.model --profile camera-model` for `--plugin lab.agent` and choose a new output directory. This can incur model charges. For a stateful tour, install and enable `lab.harness` and use `--plugin lab.harness` without a profile. The console uses the same local catalog when launched with `rigo --local rigo.local.json console --runs outputs`.

## Author a v1 package

Start from an [agent](../examples/plugins/agent), [model adapter](../examples/plugins/model), [harness](../examples/plugins/harness) or [task](../examples/plugins/task). The [manifest schema](../alpha_agent/rigo/contracts/plugins.py) and [worker SDK](../sdk/alpha_agent_sdk/__init__.py) define the interfaces.

- Build one self-contained pure Python wheel with no `Requires-Dist` entries. Use Python 3.11's standard library and the worker-provided `alpha_agent_sdk`.
- Declare exactly one entry point in the group `alpha_agent.plugins.v1`. Include `rigo.json` as package data in the top-level module. Its dotted lowercase `id` must match the entry point name.
- Set `contract` to `rigo.plugin/v1`. List the supported backends and every required tool by name. An omitted or empty tool list grants no calls. Declare `observation` and `propose` for decisions. Request `images` or `inference` only when needed.
- Declare up to 32 settings with `label`, `type` and `default`. Supported types are `string`, `integer`, `number` and `boolean`. To select a camera in a preset, set `policy` to `{"kind":"plugin","plugin":"lab.agent","settings":{"camera":"base_0_rgb"}}`. Omit `--plugin` when using a preset policy because the flag replaces it.

```toml
[project.entry-points."alpha_agent.plugins.v1"]
"lab.agent" = "lab_agent:Factory"

[tool.setuptools.package-data]
lab_agent = ["rigo.json"]
```

The worker constructs `Factory(settings=…, seed=…)` once per episode. Return one proposal from `act(view, infer)` or `None` to finish. Keep episode state on the instance. Leave request IDs, turn tracking and observation binding to Rigo.

```python
from alpha_agent_sdk import propose

class Factory:
    def __init__(self, *, settings, seed):
        self.camera = settings["camera"]

    def act(self, view, infer):
        if view["last_receipt"] or self.camera not in view["embodiment"]["cameras"]:
            return None
        return propose("focus_view", camera=self.camera)
```

Use `view["observation"]` for the current ID, instruction and available sensor fields. Check `view["tools"]` for permitted tool schemas, `view["budgets"]` for remaining work and `view["last_receipt"]` for feedback. With `images` the worker can receive up to four base64 PNG thumbnails of at most 640 × 640 pixels. The controller attaches them to model requests when the profile also has `images: true`.

| Kind | Contract and limits |
| --- | --- |
| Agent | Implement `act`. With inference permission, `infer(prompt)` returns text from the selected controller profile. |
| Model | Subclass `Adapter` and implement `prompt(view)` and `parse(response)`. This adapts a host API model and requires inference permission. |
| Harness | Subclass `Harness`. `prepare(view, infer)` runs once and `step(view, infer, artifact)` receives its result each turn. |
| Task | Declare `base_task` and up to 512 uniquely named cases with existing `source_id` and matching `partition`. An instruction override is optional. Declare no permissions or settings. The host reads the manifest and never calls the entry point. |

V1 supports a single decision plugin for evaluation. It cannot chain an agent with another plugin, load a checkpoint via `--checkpoint`, serve as a training policy or teacher, or supply executable simulators and scoring code.

## Trust, quotas and revocation

Treat plugin code, prompts and proposals as untrusted. The trusted components include the controller, Linux host, SSH account, Docker daemon, runtime, approved image, simulator and chosen inference service. Limit access to the worker account and the controller's catalog. Keep secrets out of settings, instructions and observations. A plugin can include anything it sees in a prompt sent to the selected endpoint.

The [launcher](../alpha_agent/rigo/app/plugins/transport.py) requests a non-root, read-only container with no network, host mounts or Linux capabilities, plus a 24 MiB scratch directory. It sets one CPU, 256 MiB of memory and 64 file descriptors. Inside the sandbox, `nproc` limits the unprivileged user to 24 processes. Docker's outer `--pids-limit=128` also has to accommodate gVisor's host threads. Setting the outer limit to 24 caused startup failures before Python ran. The controller checks the pending turn, observation and allowed tools. Simulator validation and episode budgets still apply.

| Limit | Enforced value |
| --- | --- |
| Wheel | 4 MiB compressed, 16 MiB expanded, 512 members, 512 KiB per metadata file |
| Protocol | 8 MiB per controller frame and 128 KiB per worker reply, including the encoded JSON envelope and trailing newline. |
| Time | `timeout_s` per handshake or turn including inference, default 60 seconds, maximum 600. The worker lifetime is capped by the remaining episode time and 900 seconds. |
| Inference | 1–32,768 characters per prompt. The complete UTF-8 request must also fit the 128 KiB worker reply limit. `max_inferences` defaults to 64 requests per episode and allows 1–512. Set `max_tokens` on the profile to bound each response. |

To revoke a package, stop any active episode and disable the current digest. Disabling prevents subsequent launches. Check the catalog again and verify that the worker has exited.

```bash
rigo --local rigo.local.json plugins disable lab.agent "$AGENT_DIGEST"
rigo --local rigo.local.json plugins list
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing, duplicate or changed package | Inspect `plugins list` for errors. Keep one wheel per ID in the configured directory. Compare the current digest with the reviewed copy. |
| Unavailable method or empty plan | Check the simulator paths, backend, tool profile, base preset and partition. Use `doctor --config` and `eval --dry-run` with the same local file as the console. |
| Worker disconnected or handshake failed | Repeat the noninteractive SSH checks. Verify the local image ID, `runsc` registration, remote CLI version, Docker access and clean standard output. |
| Inference rejected or timed out | Check `inference` permission, the selected `api_models` name, controller key environment variable, endpoint reachability, per-turn deadline and episode quota. |
| Malformed or stale decision | Remove output to stdout from plugin code. Use SDK return values and a fresh proposal for each turn. |

Run the local example and protocol checks with `python -m pytest tests/unit/test_rigo_plugin_examples.py tests/integration/test_plugin_driver.py tests/integration/test_plugin_catalog.py`. These checks use trusted fixtures and require no deployed worker.
