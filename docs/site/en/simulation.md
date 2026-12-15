# Simulation and replay

Choose a simulation path by the question you want to answer. A native transition tests the controller. A hosted run adds the harness, verification, scoring and recording.

## Check the native environment

```bash
python examples/environments/franka.py
```

The example calls `preflight`, resets a world and submits a hold command using the matching action contract. Inspect reward, termination, truncation and the simulator's success field independently.

## Review an existing run

After a [configured model run](models.md), use the first episode directory. For another run, substitute its actual path.

```python
from alpha_agent_sdk import recordings

path = "../runs/agent/episodes/00000"
print(recordings.inspect(path).to_dict())
report = recordings.validate(path)
if report.valid:
    recordings.replay(path, output="../runs/episode.html")
```

## Decide whether to execute again

`replay` renders stored evidence. `resimulate` runs archived calls in a simulator and compares them. Use only complete validated bundles from a trusted source with reviewed executable paths. Keep the new destination outside the source bundle. No physical replay is supported.
