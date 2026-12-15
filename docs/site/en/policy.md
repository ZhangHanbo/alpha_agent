# Policy Explorer

The v2 stream key is `episode_id / trial_id / skill_call_id / control_step`. Continuing preserves the scene. A restart discards queued actions, temporary references and old observations. Legacy services receive a trial-scoped skill ID.

Try the Classic LIBERO diagnostic contract. Green steps are the maximum permitted prefix. Each step corresponds to 50 ms at 20 Hz. The example OOD cutoff of 50% is illustrative and has no authority outside this page.

<div class="lab" data-lab="policy"></div>

## Work through a policy call

1. Inspect `describe()` for identity, preprocessing, required views, horizons and action representation.
2. The prehook checks freshness, task conditions and out-of-distribution (OOD) risk. Decline or obtain better evidence if unsupported.
3. Open a skill stream and infer with its actual native control count. Validate every predicted value before execution.
4. The environment may shorten the prefix. Discard the remaining prediction and reobserve. The posthook checks the object relation.
5. Close or cancel the stream. Policy history reset cannot move or reset the environment.

```bash
python examples/policies/diagnostic.py
python examples/policies/replay.py
```

These local diagnostics test wire or replay behavior. See [learned integrations](policies.md) before connecting weights.
