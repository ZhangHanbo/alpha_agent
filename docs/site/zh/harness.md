# 编写 Harness

本页原有接口用于 **v1 部署**。仿真研究通过 [Harness v2 评测](experiments.md) 使用独立的准备、计分和经验管理流程。

先确定执行边界。第三方决策包使用隔离插件 SDK。受信任的托管适配器需经宿主审查并注册。

## 查看托管契约

```python
from alpha_agent_sdk import Rigo

catalog = Rigo().registry
for name in catalog.harnesses():
    print(name, catalog.describe_harness(name).to_dict())
```

实现 `describe` 和 `run_episode(episode, model, tools, *, artifact, settings)`。通过 `episode.observe()` 读取视图，从 `tools.specs` 选择工具，并向 `episode.call` 传入本次观测 ID。根据回执更新计划，记录方法证据后结束。评分与复位由宿主负责。

## 区分准备和执行

带准备步骤的 Harness 可以通过 `DevelopmentPort.run` 在开发案例中试验，另行复位验证。保存冻结产物、模型身份和绑定摘要，评测时拒绝不匹配的组合。插件的 `Harness.prepare` 则在每个 Episode 的第一个视图中运行。

示例见 `examples/harnesses/hosted.py` 与[集成表](agents.md)。

## 在本地注册受信代码

托管示例中的绑定仅属于当前 Rigo 实例。预览和执行需复用同一客户端。使用未占用的名称，避免与已安装的适配器冲突。

```python
from alpha_agent_sdk import Rigo
from examples.harnesses.hosted import InspectCamera

host = Rigo()
host.registry.register_harness("inspect_camera", InspectCamera(), version="1.0")
```

隔离的第三方版本见 `examples/harnesses/camera.py`。
