# 打包插件

一次评测可使用一个决策插件和一个声明式任务包。从 `examples/plugins/` 开始。每个 Episode 只构造一次工厂对象，接收配置与种子。每回合返回一个获准的提议，返回 `None` 即停止。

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

## 声明 wheel

只声明一个 `alpha_agent.plugins.v1` 入口，并在包内 `rigo.json` 中写入一致的小写点分 ID。契约为 `rigo.plugin/v1`。纯 Python wheel 不能含 `Requires-Dist`，Worker 自带 SDK。示例需要相机配置，并在工具清单中声明 `focus_view`。

## 审查及启用

在本机配置中设置 `plugin_worker.directory`。安装前独立检查预构建 wheel 及其来源。将路径和经审阅的摘要代入下列命令。

```bash
rigo --local ../rigo.local.json plugins validate "$WHEEL"
rigo --local ../rigo.local.json plugins install "$WHEEL"
rigo --local ../rigo.local.json plugins enable lab.agent "$REVIEWED_DIGEST"
rigo --local ../rigo.local.json plugins list
```

摘要只标识文件内容。wheel 更新后需重新审阅。撤销时先停止当前运行，再调用 `plugins disable lab.agent "$REVIEWED_DIGEST"`。评测依赖[隔离的 Linux Worker](deploy.md)。
