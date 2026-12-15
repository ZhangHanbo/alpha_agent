# 智能体配置器

选择 v1 部署或 v2 评测。可将 v2 JSON 交给 `Rigo().evaluation.evaluate`。冻结方法需要额外的准备产物，见[准备流程](experiments.md)。

选择仿真实验的四项输入。这个离线示例会检查已知组合，导出适合源码工作区的草案。模型名引用本机设置。页面不会请求任何服务。

<div class="lab" data-lab="configure"></div>

## 使用已安装的 SDK

默认配置选择笛卡尔控制的 Franka。通过发行包安装的宿主可解析打包组件。使用源码工作区时，还需在本机配置里补全草案中的 `${alphagym_*}` 变量。

```python
from alpha_agent_sdk import RunConfig, Rigo

config = RunConfig()
client = Rigo(local="../rigo.local.json")
plan = client.preview(config)
print(plan.to_dict())
```

预览会解析案例、预算和组件身份。用 `client.doctor(config)` 检查依赖，仅在确实需要发出推理请求时设置 `probe_models=True`。修改工具配置后比较解析后的工具摘要。[模型指南](models.md)介绍了凭据管理与首次运行。
