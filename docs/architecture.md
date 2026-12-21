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
  W --> C[CAP 仿真 Worker]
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
- AlphaGym 维护 Case、执行、成功条件和正式评测的案例范围。CAP 维护 LIBERO-Pro 与固定底座 RoboCasa 的布局、仿真进程和原生判分。Studio 提供可选的交互、进程租约和证据查看。同名任务只有协议、初态和环境身份一致时才可配对。

## 所有权和信任边界

`Rigo()` 实例管理本地对象、工厂及获授权的已安装 Python 插件。初始化模型或工具时不得隐式发起远程请求。使用不同名称注册不同部署。Entry Point 在宿主进程内执行，具有该进程的 Python 权限，只安装和允许经过审阅的包。旧版隔离 wheel 继续走原有授权、摘要和子进程协议。HTTP 客户端只能选择注册名。

工具插件只能提交一次已有原语或返回只读证据。ToolPort 对外的名称、参数、授权范围和摘要来自同一份选择。底层会话可为动作插件保留其必要原语，未列出的原语不能由 Harness 直接调用。内置 `finish`、`recover` 等属于决策控制指令，不授予额外动作权限。

## 两条执行路径

[研究实验](evaluation/research.md) 通过 V3 调度单个任务及多个回合。正式模式将逐步可调用策略交给 [Gym 原生评测器](evaluation/benchmark.md)。两条路径都产生 [统一证据和统计](evaluation/metrics.md)。参见 [五套协议](evaluation/protocols.md)、[迁移指南](migration.md) 和 [重构记录](refactoring-report.md)。

## 本地运行与分工

| 模块 | 谁负责 |
|---|---|
| [SDK V3](../sdk/alpha_agent_sdk/contracts/v3.py) | Harness、TaskPort、TrialPort、方法能力和输入 Schema |
| [组件与计划](../alpha_agent/rigo/interfaces/sdk/portable.py) | 绑定有权限的方法、模型和工具，记录身份与配置摘要 |
| [CAP 路由](../alpha_agent/rigo/backends/cap.py) | 按请求与本机配置选择部署，显式调用本地 CAP 包或保留 Studio 通道 |
| `cap_harness.integration.rigo.local` | 选择匹配的模拟器、布局和经验，返回计划、绑定与执行入口 |
| [V3 引擎](../alpha_agent/rigo/evaluation/v3/engine.py) | 统一分配调试与独立测试机会，记录逐次判分，隔离实验分支 |
| [证据](../alpha_agent/rigo/evaluation/evidence.py) | 导出、复核文件清单及原生统计，核对实验差异 |

本地脚本直接使用 [Rigo SDK 或 CLI](rigo-harness-v3.md#local-cap-simulation)。`alpha.eval/v1` 的研究配置通过 `evaluation_backends` 选择本机部署，原生 V3 请求也可以明确指定 `backend=cap`。安装 CAP 包本身不会启用其方法。实验进程必须显式授权方法入口，手动调试和浏览历史可以独立使用 Studio。
