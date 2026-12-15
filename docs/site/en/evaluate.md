# Compare components and collect data

The examples below use **v1 deployment**. For simulator research, follow [Harness v2 evaluation](experiments.md) for preparation, scoring and experience management.

Use `Rigo.matrix` for named development variants. Replace exactly one of harness, model or tools per row. Pin the same environment, case order, reset evidence, budgets and scoring contract.

## The paired Franka example

| Group | Single change relative to A |
| --- | --- |
| A | `agentic_libero`, `commercial-vlm`, `matched-arm` |
| B | Switch to `capx` |
| C | Use the pinned `qwen3.5-4b` model |
| D | Add `plan_motion` to the tools |

Inspect a CLI matrix with `rigo --local ../rigo.local.json matrix --dry-run --output ../runs/plan`. Check blockers before paying for inference. Compare receipts, native verdicts, controls, wall time and model usage per case. Missing or mismatched reset evidence invalidates a pair. Two development cases give a smoke test, not a deployment success rate.

## Collect demonstrations

Use a separate training configuration and `Rigo.collect`. Preserve attempts and rejection reasons. Require explicit completion, native success and fresh replay agreement for admitted teacher traces. Keep evaluation cases outside training. See `examples/evaluation/`.
