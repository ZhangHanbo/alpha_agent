# Rigo v1 simulator runbook

The [revised design](rigo-plan.md) defines the contracts and milestone gates. New simulator commands use `alpha-agent rigo`. The original `alpha-agent agent` commands retain their flags and artifact formats. Qualified AlphaGym Relay oracle runs use the verified session.

## Configure local worker paths

Copy `rigo.local.example.json` to the gitignored `rigo.local.json` at the repository root and set the AlphaGym and LIBERO paths for this machine.

```bash
cp rigo.local.example.json rigo.local.json
```

Rigo searches `--local PATH`, `RIGO_LOCAL_CONFIG`, `./rigo.local.json`, and `~/.config/rigo/local.json` in that order. Put the `--local` flag before the subcommand. Paths defined in a local file are relative to that file. Literal worker paths in a task config are relative to the task config. The example enables dirty AlphaGym development checkouts. For qualification, omit `alphagym_allow_dirty` and pin the committed revision and assets specified by the simulator job.

Runtime V2 presets pin AlphaGym `a79c191b9b063f86c5b446019120f548570d1b6f`. Point `alphagym_root` at a compatible checkout. Development mode allows local changes at the requested revision. A different revision still requires changing the preset. Run these checks before starting an evaluation.

```bash
preset=alpha_agent/rigo/configs/alphagym_relay_v2.json
uv run --extra console rigo doctor --config "$preset"
uv run --extra console rigo eval --config "$preset" --smoke --dry-run
```

The dry run prints the resolved cases, driver and maximum budgets without starting an episode or creating the run directory. On a preset with explicit cases, `--smoke` selects the first matching case unless you name cases with `--case-id`. Generated suites retain their own smoke populations. Unlabeled cases belong to development. The oracle is unavailable on holdouts.

## Round 2 console and recordings

Install `uv sync --extra console` in Alpha Agent and install `imageio-ffmpeg` in each simulator worker environment. Start the console from the Alpha Agent checkout.

```bash
uv run --extra console alpha-agent rigo console --runs outputs
```

The console uses a loopback URL and opens it in the browser. `--no-browser` prints the launch URL instead. The launch view discovers the linked relay, composition, T08, and LIBERO configurations. Use `--config /path/to/config.json` for another local copy. Select the backend configuration, case, driver, and mode, then start the run. The Runs view can tail headless campaigns and replay saved episodes.

## Experiments and extensions

In **Experiments**, add up to 64 automatic episodes. Duplicate an entry to compare methods and edit it before previewing the queue. Turn off step approvals and choose an unattended mode. The preview shows the selected cases and maximum budgets. If a configuration changes, preview again. One queue runs at a time. Stop, manual takeover or a failed session halts the remaining episodes.

Use **Launch** to reattach after a browser reload. The server retains active sessions, eight recently finished sessions and progress for the last 16 experiments. A server restart clears that in-memory state. Saved episodes remain in **Runs**. Replay compares recorded case, reset, runtime and tool identities and reports missing evidence or differences.

Use **Extensions** to review package digests, permissions and settings before enabling a wheel. The [extension guide](rigo-extensions.md) covers the macOS controller, Linux worker, versioned SDK and four example packages. The built-in API harness preparation and teacher workflows use [the CLI](rigo-harnesses.md).

## Launch Open Tabletop

Choose **Open Tabletop**, select **Nine-block tabletop**, and enter one instruction. For example, ask to move the front-left blue block into the left target zone. Choose Manual, a configured Local Model or SSH Model, Codex, or Claude Code. The default is Manual with step approval enabled. Each launch resets the same scene and records its instruction and reset identity.

Review the finished episode from Runs. Open episodes display **Unscored**. Save an operator judgment of **Met**, **Unmet**, or **Uncertain** and an optional note. The judgment is stored in the run's `reviews/` directory beside the episode bundles. A saved judgment leaves the sealed episode valid and available to `inspect`, `validate-bundle`, and `resimulate`.

To reproduce a model launch headlessly, choose bounded auto, observe, or shadow, turn off step approvals, and save **Copy launch config** as `open.json`.

```bash
uv run --extra console --extra train alpha-agent rigo play --config open.json --output outputs/open-tabletop
```

The training extra is needed on the console host for local model inference. For SSH inference, the console host can use the console extra alone. Use `rigo eval` with a copied benchmark model launch config.

## Serve model checkpoints over SSH

On the GPU host, stage the base model and any Alpha Agent SFT or GRPO adapter directories. Copy [the model service example](../deploy/rigo/remote-models.example.json), set its model and checkpoint paths, and set `RIGO_MODEL_TOKEN` in the service environment. Start the service from the Alpha Agent checkout.

```bash
uv sync --extra remote-model --extra train
uv run --no-sync alpha-agent rigo model-serve --config gpu-models.json
curl -fsS -H "Authorization: Bearer $RIGO_MODEL_TOKEN" http://127.0.0.1:8780/healthz
```

Use the ready model's `identity.fingerprint` as `expected_model_sha256` in [local settings](../rigo.local.example.json). Add one profile per staged base, SFT, or GRPO model ID and set its `stage` for the launcher. The service verifies artifacts and retains one loaded checkpoint. Each episode acquires an exclusive, seeded inference session.

On the console host, use the same token with a key-based SSH alias whose host key is already trusted. Fill in `model_servers` and `model_profiles` in `rigo.local.json`, then choose **SSH model** and **Check connection**. Rigo owns the loopback forward and closes it when the console or CLI campaign exits. For an operator-owned forward, set `transport` to `forward` and use the same `forwarded_port`.

```bash
ssh -NT -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes \
  -L 127.0.0.1:18780:127.0.0.1:8780 rigo-gpu
```

The service receives public observations and returns proposed tool calls. The local simulator and verifier retain execution and stop control. The local bundle records the model fingerprint and inference responses. Keep the token in the environment when copying or sharing launch configurations.

- Relay uses `alphagym_relay_v2`. Use `--smoke` with `rigo eval` for the four development cases, including both forced misses.
- Composition uses `alphagym_composition`. The development selection is AlphaGym's six `validation` programs. `--split train` and the five explicit `test_*` split names preserve AlphaGym's case IDs. Run `validation_04` for a short manual case. These cases use a privileged teacher and remain development regressions. They cannot be selected as `final`.
- [Native composition v1](examples/alphagym_composition_protocol.json) uses `dual_franka` with `env_task=franka_dual_pnp_compose/v1`. Set `alphagym_source_commit` to the full SHA of the checkout that provides Case v2, along with `alphagym_root` and `alphagym_python`. The older offline Alpha Gym wheel supports the original presets only. The native route exposes 18D joint-position, width and force commands through `native_step`. Each case uses all three cameras and a 20,000-step budget. The simulator scores the full ordered program. The controller receives no target list.
- Use `--split development --smoke` to exercise one of 120 dev instances. `--split final` selects all 1,200 independent eval instances. Use the full catalog once with the frozen model and settings. Keep every result and reserve debugging, faults, demonstrations and model selection for other populations. A case ID includes its protocol, split, task and instance. The worker checks its seed and manifest digest before reset. To inspect the catalog without resetting, run `alpha-agent rigo eval --config docs/examples/alphagym_composition_protocol.json --split development --smoke --dry-run`.
- `alphagym_t08` exposes verified Flexiv skills. `alphagym_t08_planner` adds the task and motion planning tools. Both require a Linux x86-64 worker with MPlib 0.1.1 and the canonical assets. The planner profile requires the locked PDDLStream and Fast Downward checkouts and the upstream patch. Follow [AlphaGym's planner and asset setup](../../alpha_gym/docs/SETUP.md#t08-task-planner). Repeating T08 with a different seed resets the same geometry.
- The packaged AlphaGym configs name the committed Runtime V2 base. Use a committed revision containing the composition scorer and T08 tick hooks for qualification. Set `source_commit` to its full SHA. The run manifest records dirty source digests for development runs.
- Codex and Claude Code use their installed, signed-in CLIs. From the console, select **Step mode** to approve, edit, or deny proposed calls. The browser records whether evaluator evidence was visible during approval. A call already running can be stopped at the next native tick. Pause takes effect at the next call boundary.

```bash
alpha-agent rigo eval --config alpha_agent/rigo/configs/alphagym_relay_v2.json --smoke --output outputs/relay-r2
alpha-agent rigo inspect outputs/relay-r2/episodes/00000
alpha-agent rigo validate-bundle outputs/relay-r2/episodes/00000
alpha-agent rigo resimulate outputs/relay-r2/episodes/00000 --record full
alpha-agent rigo export outputs/relay-r2/episodes/00000 --html
```

Evaluation, MCP, and the console default to `video`. Demonstration collection defaults to `turns`. Use `--record full` for native-tick state, `--record turns` for turn images, or `--record off` for the smaller result and event bundle. A configuration can set `"recording": {"level": "video", "fps": 10}`. The local Runtime V2 relay measured about 216 ms median to render a synchronized three-camera frame set and about 8 ms per set for encoding and recording already-rendered frames. Use `turns` for throughput measurements.

In the four development relay cases, both revisions scored 4/4 native successes and recovered both forced misses. In smoke order, native controls changed from 1,106, 1,258, 1,010, and 1,160 on v0.1 to 753, 885, 789, and 937 on Runtime V2. The higher-level case IDs are matched across two simulator revisions.

## Verify LIBERO

From the Alpha Agent checkout, provision the pinned source and its MuJoCo worker, then run the parity script.

```bash
uv sync --extra mcp
uv run --extra mcp alpha-agent rigo provision libero
uv run --extra mcp python scripts/smoke_libero.py --output outputs/libero-v1-parity
```

The Spatial case exercises a zero-control workspace denial, a side-effect-free preview, and a bounded commit. The Object case picks and places the alphabet soup can from calibrated public RGB-D points. Both drivers must agree on the receipts and native score. The Object case also requires native task success. Each run writes a trace and a separate evaluator annex.

## AlphaGym faults and training

Set the simulator paths in a copy of the [fault-matrix config](../alpha_agent/rigo/configs/alphagym_faults.json) using the pinned AlphaGym setup in the [design](rigo-plan.md#8-milestone-m0-v01-relay-demo).

```bash
alpha-agent rigo eval --config ALPHAGYM.json --smoke --output outputs/rigo-faults
alpha-agent rigo collect --config ALPHAGYM.json --smoke --output outputs/rigo-demonstrations
alpha-agent rigo train sft --config MODEL.json --demonstrations outputs/rigo-demonstrations/dataset \
  --output outputs/rigo-sft --steps 32
alpha-agent rigo train grpo --config MODEL.json --sft-checkpoint outputs/rigo-sft/checkpoint-000032 \
  --output outputs/rigo-grpo --steps 1 --smoke
```

Set `policy.kind` to `model` and use the pinned Qwen or MiMo model options from the [agent training guide](agent-training.md) in `MODEL.json`. A GRPO group uses fresh resets of the same training case and rewards the native outcome. Collection exports only native successes that survive replay. Evaluator fault schedules and ground truth stay in the private annex.

## RPent on AlphaGym Relay

From the Alpha Agent checkout, make the RPent core package available to the
host Python. The adapter has been tested with RPent commit
`6b7255bf86dfdd7fc2feece5ff5605b949441a89`. Use the AlphaGym worker and source
paths from the Relay Runtime V2 config. The model provider reads credentials
from its usual environment variables.

Save this example as `relay-harness.json` in the Alpha Agent checkout. Replace
the model ID with the provider-prefixed model you want to run.

```json
{
  "rigo_config": "alpha_agent/rigo/configs/alphagym_relay_v2.json",
  "method": {"kind": "rpent"},
  "agent": {
    "kind": "api",
    "model": "openai-chat:YOUR_MODEL",
    "max_tokens": 8192,
    "max_turns": 90,
    "timeout_s": 900,
    "reasoning_effort": "none"
  },
  "tools": {"profile": "manipulation", "disable_providers": ["sam3"]},
  "partition": "development"
}
```

```bash
uv run --extra mcp --with-editable ../RPent alpha-agent harness run \
  --config relay-harness.json --case-id relay-10005-left_to_right-nominal \
  --output outputs/rpent-relay
```

The `agent` block accepts `base_url` for a custom provider endpoint,
`no_images` for a text-only setting, and `instructions` for additional
guidance. You can put either the agent or the tools block in a JSON file and
refer to it from the config. Use `--agent FILE` and `--tools FILE` to replace
those blocks at the command line. Paths in the harness config are relative
to that file. The base Rigo config resolves its worker paths relative to the task
config as described above.

To pass a portable tool library, add `"libraries": ["skills/my-relay-skill"]`
to the tools block. Each library entry is a UTF-8 guidance file or a directory
containing `SKILL.md`. The planner receives that guidance with its task
instruction. Library paths are relative to the JSON file declaring the tools
block, and the run records each file's hash. Executable tools are selected by
the Rigo profile, capability set, and configured providers.

Rigo writes the effective environment and tool configuration to
`rigo-config.json`, the shared episode bundle to `episodes/`, and RPent's
planner result to `episodes/00000/method.json`. The native result is in
`episodes/00000/result.json`. Use the exported config to evaluate a trained
checkpoint with the same cases and tool profile.

```bash
uv run --extra train alpha-agent rigo eval \
  --config outputs/rpent-relay/rigo-config.json --checkpoint PATH_TO_CHECKPOINT \
  --case-id relay-10005-left_to_right-nominal --output outputs/checkpoint-relay
```

Match `tool_profile_sha256` and `realized_reset_sha256` in the two
`protocol.json` files. Both drivers use the same Rigo action schema and
dispatcher. The planner's SDK tool envelopes and the trainable model's
prompt rendering have different formats. The [implementation plan](archive/training-free-harness-plan.md)
describes the other workflow adapters.

## External clients and safety configuration

`alpha-agent rigo external codex` and `alpha-agent rigo external claude` take `--config`, `--case-id`, and `--output`. Each client gets one simulator episode over MCP. The saved simulator score is the source of the task result.

The default managed ceiling is `bounded_auto`. An operator can export `RIGO_MANAGED_POLICY` pointing to a JSON document with a `ceilings` map keyed by backend. Task configs can tighten the ceiling. The session records the effective ceiling and the tool, prompt, embodiment, and case digests.

LIBERO previews currently assess workspace feasibility. The worker enforces native control counts and checks the motion lease at every tick. The optional HIVE `vla_act` path requires a loopback policy server with matching checkpoint and action-contract metadata. Its simulator envelope checks emitted actions against calibrated workspace and speed bounds before dispatch. Hardware compliance, certified force limits, and stop validation are hardware milestone gates.

## Module tests

Run `uv run --extra console --group dev pytest -m 'not sim and not gpu and not training and not policy_wire'` for the hosted suite. For the pinned LIBERO tests, set `RIGO_SIM_LIBERO_ROOT` and `RIGO_SIM_LIBERO_PYTHON` to the provisioned checkout and worker, then run `pytest -m sim_libero`. The legacy AlphaGym and Runtime V2 tests use the corresponding `RIGO_SIM_ALPHAGYM_*` and `RIGO_SIM_ALPHAGYM_V2_*` settings.
