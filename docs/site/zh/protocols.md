# 对外契约

从 [Harness v2 评测](experiments.md) 查看接口与兼容规则。

Python 包版本标识发行物。每个传输或结构契约分别计版。遇到未知契约先拒绝，再调查兼容性。

| 契约 | 边界 | 核对项 |
| --- | --- | --- |
| `rigo.contract/v1` | 会话调用及回执 | 请求与观测 ID、阶段、状态和验证 |
| `rigo.harness/v1` | 受信托管方法 | Episode、模型与工具端口，可选准备阶段 |
| `rigo.harness/v2` | 实验协议 | 显式经验、预算、恢复和调试范围。需另查运行时支持。 |
| `rigo.plugin/v1` | 隔离决策 Worker | 摘要、权限、种子、回合和提议 |
| `rigo.model/v1` | Rigo 模型服务 | 会话、指纹和响应身份 |
| `hive.learned/v1` | 学习策略 | 流身份、元数据、动作表示与长度 |
| `rigo.station/v1` | 只读证据 | 固定的工位身份和未变化的命令计数 |
| `rigo.event/v1` / `rigo.bundle/v1` | 存档证据 | 顺序、完整性和文件校验 |

## 选择正确的调用方式

公开 SDK 的 `Episode.call` 返回有类型的 `TurnResult`。托管 `EpisodePort` 使用字典视图。插件返回单条提议，宿主将其绑定到当前观测。MCP 客户端发现会话当前的工具规范。不要跨接口直接转发 Worker 原始消息。
