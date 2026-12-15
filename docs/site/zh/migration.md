# 迁移与变更记录

## 1.2.0

保留 v1 和插件导入。仿真评测改用 `Rigo.evaluation`，在 v2 工厂注册表注册新实例。旧版嵌套改写限额只能用于部署。将草稿限制迁到 `settings.rsi.max_submissions`，计分上限迁到顶层 `revision_limits`。历史资料缺少成本时保留未知。[完整迁移示例](experiments.md)

Python 改动按包版本追踪，传输兼容性查阅[协议表](protocols.md)。切换组件前保留一份已验证的 Bundle。

## 1.1.0

SDK 新增类型契约、宿主客户端、单次使用的 Episode 上下文，以及独立的记录、环境和策略模块。插件开发使用 `alpha_agent_sdk.plugins`，应用开发使用 `alpha_agent_sdk.Rigo`。host 扩展单独固定各组件包。

## 从 1.0.0 升级

原始 SDK 服务于隔离决策插件。已有工厂与提议模式仍可使用。插件 wheel 继续保持无依赖，Worker 内避免导入宿主客户端。

## 迁移应用代码

将运行时内部导入替换为 SDK 记录。显式传递观测 ID，调用 `finish`，分别检查执行状态与原生任务结果。重新生成计划，比较案例、预算和工具绑定摘要后再运行。保留旧清单供回退核对。
