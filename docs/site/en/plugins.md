# Package a plugin

One evaluation can use a decision plugin and a declarative task package. Start from `examples/plugins/`. A factory receives settings and a seed once per episode. Return one allowed proposal per turn, or `None` to stop.

```python
from alpha_agent_sdk.plugins import propose

class Factory:
    def __init__(self, *, settings, seed):
        self.camera = settings["camera"]

    def act(self, view, infer):
        if view["last_receipt"]:
            return None
        return propose("focus_view", camera=self.camera)
```

## Declare the wheel

Use a single `alpha_agent.plugins.v1` entry point and a matching lowercase dotted ID in the package's `rigo.json`. The contract is `rigo.plugin/v1`. The pure Python wheel must have no `Requires-Dist`. The worker provides the SDK. The example needs a camera setting and `focus_view` in its tools.

## Review and enable

Set `plugin_worker.directory` in the local config. Inspect the prebuilt wheel and its origin independently before installation. Substitute the reviewed digest and wheel path.

```bash
rigo --local ../rigo.local.json plugins validate "$WHEEL"
rigo --local ../rigo.local.json plugins install "$WHEEL"
rigo --local ../rigo.local.json plugins enable lab.agent "$REVIEWED_DIGEST"
rigo --local ../rigo.local.json plugins list
```

The validated digest identifies bytes. A changed wheel needs fresh review. To revoke it, stop active work and use `plugins disable lab.agent "$REVIEWED_DIGEST"`. Evaluation requires the [isolated Linux worker](deploy.md).
