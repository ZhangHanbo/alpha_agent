# 仿真与回放

根据问题选择仿真路径。原生状态转移用于测试控制器。托管运行还包含决策、验证、评分和记录。

## 检查原生环境

```bash
python examples/environments/franka.py
```

该示例调用 `preflight`，复位场景后提交与动作契约匹配的保持指令。分别查看奖励、自然终止、外部截断及仿真器的成功字段。

## 查看已有运行

完成[模型运行](models.md)后，取首个 Episode 的存档目录。其他运行请替换为实际路径。

```python
from alpha_agent_sdk import recordings

path = "../runs/agent/episodes/00000"
print(recordings.inspect(path).to_dict())
report = recordings.validate(path)
if report.valid:
    recordings.replay(path, output="../runs/episode.html")
```

## 决定是否重执行

`replay` 仅渲染存档证据。`resimulate` 在仿真器中重跑存档调用并比较结果。仅对可信、完整、校验通过且已审查可执行路径的 Bundle 执行重仿真。输出路径要在原始 Bundle 之外。此功能不支持真机重放。
