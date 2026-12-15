# Playgrounds and benchmarks

Discover available families first. Listing a name does not provision its native simulator, licenses or assets.

```python
from alpha_agent_sdk import environments as envs

print(envs.list_envs())
print(envs.list_tasks("dual_franka"))
spec = envs.preflight("dual_franka", task="block_transfer")
print(spec.checked)
```

| Family | Configuration to verify |
| --- | --- |
| `dual_franka` | Dual Franka, block transfer or composition, control mode |
| `dual_flexiv` | Dual Flexiv, T08 assets and planner dependencies |
| `autolife` | Existing remote simulator and scene |
| `libero_classic` / `libero_pro` | Distinct Classic and Pro task catalogs, action and image conventions |
| `behavior_1k` / `robocasa365` | Native assets, task splits and dedicated workers |

## Add a simulation

`checked=catalog` confirms membership. `native_case` indicates the adapter checked a specific case. For a new playground preset, use AlphaGym's `register_playground_preset`. A new benchmark needs its own native adapter. Declare capabilities, reset identity, native action specification and termination semantics. Preserve reward, termination and truncation from `step`.

Test a fixed seed, a valid idle command and a rejected malformed action. Ensure a failed transition with uncertain effect cannot be blindly retried. Use a separate [station attachment](hardware.md) for real observations.
