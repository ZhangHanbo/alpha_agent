# Agent Configurator

Choose v1 deployment or v2 evaluation. Pass v2 JSON to `Rigo().evaluation.evaluate`. Frozen methods also need a [preparation result](experiments.md).

Select four inputs for a simulation. This offline example checks known combinations and exports a draft for a source checkout. Profile names refer to your local settings. No endpoint is contacted.

<div class="lab" data-lab="configure"></div>

## Start from the installed SDK

The portable defaults target Franka in Cartesian mode. The installed host resolves packaged components. When using a source checkout, resolve the draft's `${alphagym_*}` variables in the local file as well.

```python
from alpha_agent_sdk import RunConfig, Rigo

config = RunConfig()
client = Rigo(local="../rigo.local.json")
plan = client.preview(config)
print(plan.to_dict())
```

Preview resolves selected cases, budgets and identities. Use `client.doctor(config)` to check dependencies and `probe_models=True` only when you intend to send a request. Compare the resolved tool digest after changing a profile. The [model guide](models.md) covers credentials and a first run.
