# Write a harness

The examples below use **v1 deployment**. For simulator research, follow [Harness v2 evaluation](experiments.md) for preparation, scoring and experience management.

Choose the execution boundary first. Use the isolated plugin SDK for a third-party decision package. A trusted hosted adapter requires host review and registration.

## Inspect the hosted contract

```python
from alpha_agent_sdk import Rigo

catalog = Rigo().registry
for name in catalog.harnesses():
    print(name, catalog.describe_harness(name).to_dict())
```

Implement `describe` and `run_episode(episode, model, tools, *, artifact, settings)`. Read `episode.observe()`, select a schema in `tools.specs` and pass the observation ID to `episode.call`. Use the returned receipt to replan. Persist method evidence, then finish. The host owns scoring and reset.

## Separate preparation from execution

A preparing harness may use `DevelopmentPort.run` for trials and a distinct verification reset. Save the frozen artifact, model identity and binding digest. Reject mismatches at evaluation. A plugin's `Harness.prepare` runs on its first view inside an episode instead.

See `examples/harnesses/hosted.py` and the [integration table](agents.md).

## Register trusted code locally

In the hosted example, the binding is local to that Rigo instance. Keep the same client for preview and execution. Use a new name to avoid colliding with an installed adapter.

```python
from alpha_agent_sdk import Rigo
from examples.harnesses.hosted import InspectCamera

host = Rigo()
host.registry.register_harness("inspect_camera", InspectCamera(), version="1.0")
```

For an isolated third-party version see `examples/harnesses/camera.py`.
