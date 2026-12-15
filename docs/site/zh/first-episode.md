# 首个 Episode

最短路径使用已安装的本地仿真，无需模型账号和策略服务。请从解压后的目录运行，指定全新的输出路径。

```bash
python examples/quickstart/smoke.py --output ../runs/first
```

## 先看结果

示例用于确认宿主和仿真器可以协作。检查终端输出与落盘记录。链路自测通过仍需单独核对任务完成情况。[Episode 探索器](episode.md)展示这两种结果的差别。

本地诊断模型依次选择 `project_target` 和 `gripper_set`，预期两次工具调用、十个控制步。在 `../runs/first/report.json` 核对 SDK、CLI、手动 Episode、重仿真和策略诊断结果。用 `../runs/first/replay.html` 查看存档时间线。

## 自己控制决策循环

以下示例查询仿真相机中的一个像素，读取验证结果后显式结束。如果该点没有有效深度，像素投影可能失败。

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

上下文只能进入一次。调用 `finish` 之前退出会留下不完整记录。若还需调用工具，请使用最新的观测 ID。完整脚本见 `examples/episodes/manual.py`。

[配置智能体](configure.md) · [检查与回放](simulation.md)
