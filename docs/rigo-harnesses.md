# Rigo harness and teacher runs

See [Rigo v2 simulation evaluation](rigo-v2.md) for separate target-task search and scoring costs, the Python registry and the Studio client. The original v1 workflows below remain available.

A run config selects the harness, API model, tools, and AlphaGym environment independently. A harness adapter implements `run_episode` and can implement `prepare` for development-time exploration and verification. The adapter receives an episode port, a model client, and resolved tool bindings. Rigo records each reset, dispatches calls, enforces budgets, and evaluates the native outcome. [Hosted interface](../alpha_agent/rigo/app/harnesses.py) · [Adapters](../alpha_agent/integrations/harnesses/)

## Run the paired Franka development cases

Run from the Alpha Agent repository in an environment with Rigo, HTTP and image support. Install the sibling CAP hosted package or put its `src` directory on the import path. The simulator runs in the separate AlphaGym interpreter. Copy [the local example](../deploy/rigo/matrix.local.example.json) to a new file in the repository root. Update the AlphaGym pin and the named model deployments. Keep credentials in the environment. Never point this matrix at a physical station.

| Transport | Profile settings | What the host does |
| --- | --- | --- |
| `codex_cli` | Authenticated CLI, model, revision | Uses an isolated read-only invocation with the public images and tool descriptions. The revision labels the CLI and configured model. |
| `vllm` | Self-hosted Chat Completions URL, served model ID and revision | Calls an existing endpoint. The transport describes the API. Record the actual engine separately. |
| `commercial_api` | Provider URL, deployment ID, revision, `key_env` | Resolves the key from the named environment variable. |

The matrix uses `commercial-vlm` for A, B and D. Select a commercial endpoint by replacing that profile with the edited `hosted-example` fields. C requires the pinned `qwen3.5-4b` profile. Host weights on the Linux 5090 server. The Mac needs only the endpoint. No matrix command downloads weights.

```bash
export PYTHONPATH="$PWD/../agentic-on-liberopro/src:$PWD/../alpha_gym"
rigo --local rigo.local.json matrix --dry-run --output outputs/franka-plan
rigo --local rigo.local.json matrix --groups ABD --output outputs/franka-baseline
rigo --local rigo.local.json matrix --groups C --output outputs/franka-model
rigo matrix-report outputs/franka-baseline outputs/franka-model --output outputs/paired.json
```

Each command expects a fresh destination. A dry run resolves profiles and checks workers. Only a real run probes the model and starts episodes. Reports require two sealed bundles per group, matching reset witnesses, one expected component change, model completions, tool receipts and a native verdict. A partial report exits nonzero and preserves missing groups and evidence gaps. Inspect the Deployment panel for archived results. The matrix sets a common six-turn cap, 64 tool calls, 1,600 control steps, 400 per call, 900 seconds and zero RSI edits.

For a running **simulated** CAP MCP station matching [the sample pins](../deploy/rigo/yam-sim.json), use `rigo doctor --config deploy/rigo/yam-sim.json --output outputs/sim-check` and `rigo live --config deploy/rigo/yam-sim.json --output outputs/sim-observe`. These commands require the MCP SDK and AlphaGym. They borrow an existing service, record one or two fresh observations, and check that the command counter stays unchanged. They never launch CAP, reset a robot, or grant motion. The sample pins do not attest physical hardware.

## Configure the simulator and model

Use a clean AlphaGym checkout containing the public environment API and the bridge's measured-state hooks. Set `alphagym_root`, `alphagym_python`, and `alphagym_source_commit` in `rigo.local.json`. Use the full SHA from `git -C <alphagym-root> rev-parse HEAD`. The bridge checks this pin and the checkout state before running an episode.

Add `api_models` to the same local file. This example uses a local vLLM server. Set `base_url` to the selected commercial or Claude-compatible gateway URL and `key_env` to the name of its credential environment variable when required. Use the model ID advertised by the endpoint. [Model profile](../alpha_agent/rigo/drivers/chat.py)

```json
{
  "api_models": {
    "household-api": {
      "base_url": "http://127.0.0.1:8000/v1",
      "model": "your-served-model-id",
      "images": true,
      "tool_calls": true,
      "timeout_s": 60,
      "max_tokens": 2048
    }
  }
}
```

The local profile supplies the URL and model capabilities. Rigo sends a Chat Completions preflight request with an image and a required tool call when those capabilities are enabled. The simulator is untouched during preflight. Set `token_parameter` to `max_completion_tokens` for endpoints that use that request field. Run metadata records the configured and returned model identities, generation limits, and request usage. The credential value stays in the client process.

```bash
uv run --extra remote-model rigo eval \
  --config docs/examples/alphagym_harness.json \
  --smoke --output outputs/cap-franka
```

## Select a harness and tool profile

| `harness.kind` | Suggested profile | Adapter behavior |
| --- | --- | --- |
| `agentic_libero` | `matched-arm` for Franka | Default hosted adapter for a model-only selection. Accepts public observations, makes structured decisions, and can validate bounded episode-local RSI candidates. [Protocol](../alpha_agent/rigo/contracts/harness.py) |
| `cap` | `cap.franka` | Generates a Python policy with few-shot context and recursively fills missing helpers. [CaP](https://code-as-policies.github.io/) |
| `capx` | `capx.m2` | Uses RGB and execution feedback to repair programs on the same reset. Requires images. [CaP-X M2](https://proceedings.mlr.press/v306/fu26u.html) |
| `aspire` | `aspire.cap` | Iterates on development resets, verifies on a separate reset, and freezes the resulting program. [ASPIRE](https://github.com/NVlabs/ASPIRE) |
| `rax` | `rax.libero-pro` | Explores through structured calls, compiles `main(ctx)`, and rehearses it on a separate reset. [RAX](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/docs/ARCHITECTURE.md) |

These hosted ports implement the listed loops through Rigo's program runner. The suggested profiles express each method's intended tools. Each requires an AlphaGym adapter and providers that can supply its contracts. The public Cartesian Franka bridge currently qualifies `matched-arm` for camera selection, depth projection, end-effector motion, and gripper width. A gripper width receipt verifies width. Native scoring determines task success.

Use `matched-arm` for paired runs on that bridge with the same ordered cases, canonical tool digest, provider revisions, and budgets. Keep suggested-profile results separate. The effective binding digest includes wrapper names and versions, capabilities, categories, schemas, frames, units, and provider identifiers. Use `tools.bindings` to give a tool a harness-facing name and, when necessary, an explicit argument conversion. This binding accepts integer pixel coordinates and dispatches a canonical `project_target` call. [Registry and wrappers](../alpha_agent/rigo/runtime/tools/bindings.py)

```json
{
  "profile": "matched-arm",
  "bindings": {
    "pixel_to_position": {"tool": "project_target", "wrapper": "pixel_xy"}
  }
}
```

To substitute a segmentation provider, register a factory under a stable `kind`, then put that kind and its pinned configuration in `tools.providers.sam3`. Providers return image-aligned masks, boxes, and scores under the segmentation contract. The existing SAM3 configuration works without a `kind` field. [Provider registration](../alpha_agent/rigo/runtime/tools/providers/__init__.py)

ASPIRE and RAX use development cases for exploration and a separate case for verification. Select final cases explicitly or use `--split final` to keep those resets out of preparation. You can also set `harness.artifact` to a previously frozen `harness-artifact.json`. The Rigo campaign records the program digest, tool bindings, dispatched requests, and model usage. Generated Python runs in an OS sandbox with a bounded tool channel and no simulator or model credentials. macOS uses `sandbox-exec` and Linux requires a working `bwrap` installation.

For RPent, pass the existing RPent spec to `rigo eval --config` and select its partition with `--split`. Rigo owns the same campaign and episodes while the optional RPent SDK retains its planner and model lifecycle. [RPent setup](rigo-v1-runbook.md#rpent-on-alphagym-relay)

## Collect and prepare demonstrations

Set `teacher.kind` to `codex`, `claude`, `api`, or `pddlstream`. Codex and Claude Code attach through the Rigo-only MCP server from their signed-in CLI. The API teacher uses the configured harness and Chat Completions profile. PDDLStream requires its locked solver runtime and the train-only Franka `block_transfer` domain with `simulator.pddlstream` enabled. Keep planner provenance for known-scene inputs. [Teacher bindings](../alpha_agent/rigo/app/teacher_bindings.py)

For the Franka PDDLStream pilot, set `ALPHA_GYM_PDDLSTREAM_ROOT` to the provisioned locked PDDLStream checkout with its Fast Downward release binary. The sample config caps Cartesian translation at 8 mm per native tick. Collect `relay-1005-left_to_right-nominal` with `--case-id` to repeat the qualified training reset. [Franka teacher config](examples/alphagym_pddl_teacher.json)

```bash
uv run --extra mcp --extra remote-model rigo collect \
  --config teacher.json --output outputs/teacher
uv run --extra agent rigo prepare-data \
  --config teacher.json --source outputs/teacher --output outputs/dataset
```

Collection keeps the ordered training population and records every attempt. A trace needs a valid teacher audit, an explicit finish, native task success, and matching fresh replay before admission. `prepare-data` writes the existing dataset format. Native RoboCasa `pretrain` and BEHAVIOR `train` cases can enter the training inventory when their adapter gates pass. Hold out RoboCasa `target` and BEHAVIOR `public_test`. [Training workflow](agent-training.md) · [Mobile qualification](household-training.md)

Use `teacher.order` during preparation to prefer verified traces from specific teachers when several sources cover the same case. A rejected higher-priority trace leaves the case open to the next source. Set `teacher.student_tools` for any trace that calls the known-scene PDDLStream planner. Preparation replays the physical skills with the student's resolved tools and regenerates its public observations, receipts, and history. The original planner episode must also pass replay. Both the teacher and student profile digests remain available in the source evidence.

An explicit case `instruction` overrides the environment instruction in the public AlphaGym bridge. Freeze it as part of the case. A planner-assisted case can also specify `student_instruction` to supply the same task goal without its teacher guidance during the student replay.
