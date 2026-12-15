# Alpha Agent

Alpha Agent studies how compact vision-language models learn to call robot tools from simulator feedback. The first experiments target AlphaGym tabletop manipulation. The RLinf integration provides a bounded LIBERO-Spatial post-training smoke test with checkpoint resume and paired evaluation.

- [Rigo framework design](docs/rigo-plan.md) and [v1 simulator runbook](docs/rigo-v1-runbook.md)
- [Round 3 local qualification](docs/rigo-round3-qualification.md)
- [RPent on AlphaGym Relay](docs/rigo-v1-runbook.md#rpent-on-alphagym-relay)
- [Tool-agent training and simulator runbooks](docs/agent-training.md)
- [Install and develop isolated Rigo extensions](docs/rigo-extensions.md)
- [API harnesses and AlphaGym environment runs](docs/rigo-harnesses.md)
- [Research roadmap](docs/roadmap.md)
- [Priorities and open issues](docs/todo.md)
- [Literature and pinned sources](docs/literature/README.md)
- [RLinf pilot runbook](docs/experiments/rlinf_libero_pilot/spec.md)
- [RLinf pilot results](docs/experiments/rlinf_libero_pilot/record.md)

## Project layout

```text
alpha_agent/rigo/
  app/          episode and run orchestration
  backends/     simulator adapters
  configs/      shipped presets
  contracts/    tool, backend, driver, and wire types
  core/         shared utilities and errors
  drivers/      planner and model clients
  eval/         case selection, scoring, and comparison
  experiments/  household recipe, intake, and reporting
  interfaces/   CLI, console, and model and MCP transports
  learn/        flat dataset, rollout, and training modules
  recording/    episode bundles and replay evidence
  runtime/      session, worker, tools, verification, and belief
```

Old Rigo Python imports resolve lazily through a shared compatibility resolver. The source tree and wheel contain the canonical directories. Run API harnesses with `rigo eval` and teachers with `rigo collect`. The default `agentic_libero` adapter, four code-policy adapters, optional RPent adapter, and RLinf integration live under `alpha_agent/integrations/`. Existing `alpha-agent rigo` and `alpha-agent harness run` commands remain available.

## Run Rigo locally

Copy `rigo.local.example.json` to `rigo.local.json` and set your simulator checkout and worker Python paths. The runbook covers worker provisioning and task setup.

```bash
uv run --extra console alpha-agent rigo console --runs outputs
```

Use `rigo doctor --config alpha_agent/rigo/configs/alphagym_relay_v2.json` to check a preset. Use `rigo eval --config PATH --dry-run` to inspect case IDs and per-episode limits. The console's **Experiments** page previews and queues automatic runs.

The [extension SDK](sdk/alpha_agent_sdk) and [example packages](examples/plugins) cover model adapters, agents, harnesses and declarative tasks. The controller discovers reviewed wheels without importing their code. Decision plugins require an isolated Linux worker, which the macOS console can reach over SSH. See the [deployment and authoring guide](docs/rigo-extensions.md).

## Run the pilot

Use Python 3.11 or 3.12 for Alpha Agent. Install the pinned RLinf runtime and supervised checkpoint following the [pilot runbook](docs/experiments/rlinf_libero_pilot/spec.md).

```bash
uv run alpha-agent post-train --help
```

The paired evaluation reuses the HIVE LIBERO scorer and websocket wrappers from the neighboring `hive-umi-openpi` checkout. Run it with HIVE's Torch and simulator extras.

```bash
agent_root="$PWD"
hive_root="$(cd ../hive-umi-openpi && pwd)"
uv run --project "$hive_root" --extra torch --extra sim --with-editable "$agent_root" \
  alpha-agent evaluate --help
```

New local runs can write to `outputs/`. Checkpoints, virtual environments, and cached source copies are Git-ignored.
