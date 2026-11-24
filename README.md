# Alpha Agent

Alpha Agent studies how compact vision-language models learn to call robot tools from simulator feedback. The first experiments target AlphaGym tabletop manipulation. The RLinf integration provides a bounded LIBERO-Spatial post-training smoke test with checkpoint resume and paired evaluation.

- [Tool-agent training and simulator runbooks](docs/agent-training.md)
- [Research roadmap](docs/roadmap.md)
- [Priorities and open issues](docs/todo.md)
- [Literature and pinned sources](docs/literature/README.md)
- [RLinf pilot runbook](docs/experiments/rlinf_libero_pilot/spec.md)
- [RLinf pilot results](docs/experiments/rlinf_libero_pilot/record.md)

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
