# Alpha Framework 的组件和运行边界

从 [实验配置](experiment-config.md) 开始。新实验使用 `alpha.eval/v1`。这个版本标识的是配置协议，Research 执行层继续使用 Harness V3。旧 V1、V2、V3 调用及其产物仍由原来的解析器读取。

```mermaid
flowchart TD
  SDK[Python SDK] --> R[Rigo 组件注册与计划]
  CLI[rigo eval] --> R
  UI[Studio] --> R
  R --> H[Harness]
  H --> M[ModelPort]
  H --> T[ToolPort 和 TrialPort]
  T --> S[执行许可、幂等和预算]
  S --> W[受控动作或只读回执]
  W --> G[AlphaGym 环境]
  W --> C[Studio 仿真 Worker]
  W --> L[可选 HIVE 推理服务]
  R --> B[Benchmark 逐步策略]
  B --> E[AlphaGym 原生评测器]
  E --> G
  E --> RPT[证据与统计]
  S --> RPT
```

## 组件

- [Harness](plugins/harness.md) 持有算法和回合内状态。它通过公开端口读取观测、请求动作或提交受控程序。调试、冻结和独立初始化由宿主调度。
- [Model](plugins/model.md) 持有推理能力、模型身份和结构化输出协议。调用审计在宿主进行。
- [Tool](plugins/tool.md) 实现一个公开能力。工具列表只包含名称，列表顺序与提供给 Harness 的顺序一致。HIVE 是可选的学习型动作工具。
- AlphaGym 维护 Case、执行、成功条件和正式评测的案例范围。Studio 的本地仿真保留后端标识。同名任务只有协议、初态和环境身份一致时才可配对。

## 所有权和信任边界

`Rigo()` 实例管理本地对象、工厂及获授权的已安装 Python 插件。初始化模型或工具时不得隐式发起远程请求。使用不同名称注册不同部署。Entry Point 在宿主进程内执行，具有该进程的 Python 权限，只安装和允许经过审阅的包。旧版隔离 wheel 继续走原有授权、摘要和子进程协议。HTTP 客户端只能选择注册名。

工具插件只能提交一次已有原语或返回只读证据。ToolPort 对外的名称、参数、授权范围和摘要来自同一份选择。底层会话可为动作插件保留其必要原语，未列出的原语不能由 Harness 直接调用。内置 `finish`、`recover` 等属于决策控制指令，不授予额外动作权限。

## 两条执行路径

[研究实验](evaluation/research.md) 通过 V3 调度单个任务及多个回合。正式模式将逐步可调用策略交给 [Gym 原生评测器](evaluation/benchmark.md)。两条路径都产生 [统一证据和统计](evaluation/metrics.md)。参见 [五套协议](evaluation/protocols.md)、[迁移指南](migration.md) 和 [重构记录](refactoring-report.md)。
