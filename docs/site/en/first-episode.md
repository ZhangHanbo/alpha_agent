# First episode

The shortest path uses the installed simulation. It needs neither a model account nor a policy server. Run this from the extracted archive with a new output path.

```bash
python examples/quickstart/smoke.py --output ../runs/first
```

## Inspect before acting

The example checks that the host and simulator can work together. Review its printed checks and saved episode. A successful smoke test does not prove task completion. Use the [Episode Explorer](episode.md) to see the difference.

The loopback model selects `project_target` and `gripper_set`. The smoke check expects two calls and ten controls. Compare the SDK and CLI records, manual episode, resimulation and diagnostic policy in `../runs/first/report.json`. Open `../runs/first/replay.html` for the saved timeline.

## Own the decision loop

The manual example queries a pixel in a simulated camera. It explicitly ends the episode after reading the verification result. A pixel can fail to project when depth is missing.

```python
from alpha_agent_sdk import Rigo

client = Rigo()
with client.episode(
    "examples/quickstart/franka.json",
    case_id="relay-10005-left_to_right-nominal",
    output="../runs/manual",
) as ep:
    view = ep.observe()
    turn = ep.call(
        "project_target",
        {"camera": "base_0_rgb", "pixel": [144, 100]},
        observation_id=view.observation.id,
    )
    print(turn.receipt.verification.verdict)
    result = ep.finish(reason="operator_stop")
```

The context is single-use. Leaving it before `finish` preserves incomplete evidence. If another tool is needed, use a fresh observation ID. See `examples/episodes/manual.py` for the complete script.

[Configure an agent](configure.md) · [Inspect and replay](simulation.md)
