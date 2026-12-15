# Harness v2 评测

使用 **v2** 在仿真中衡量解决新任务的完整在线代价。普通运行、组件对照和真机只读证据沿用 [v1 部署](rsi.md)。Studio 评测端点和受信 Harness 均无权操作真机。

## 跟踪一个案例

Task 定义目标。Case 固定任务、环境、初始化方式和 seed。一个计分 Episode 绑定一个 Case、方法版本、模型、已解析工具、起始经验和共享预算。更换 seed 开启新的 Episode。只有计分 Episode 进入成功率分母。

<pre class="mermaid">
flowchart LR
    A[离线开发] --> B[Experiment]
    B --> C[目标任务准备]
    C --> D[冻结产物]
    D --> E[计分 Episode]
    B --> E
    E --> F[Trial]
    F -->|原场继续或恢复| F
    F -->|重启| G[新 Trial]
    F --> H[原生评分]
    G --> H
</pre>

Experiment 关联任务准备和计分。分开保存离线开发、目标调试、独立验证和计分证据。禁止向准备阶段回传计分反馈。Studio 的 Dialog 只提供交互入口，费用归属取决于实际任务和用途。

## 从 SDK 运行

安装宿主后，用确定性模型和新建的输出目录运行 Franka 示例。

```bash
python examples/evaluation/paired.py --output ../runs/paired
```

使用已有仿真 Studio 时，将以下配置保存为 `aspire.json`。模型和工具名应与该服务已注册的配置一致。运行下列 Python 示例可能产生模型费用。

```json
{"contract":"rigo.harness/v2","backend":"studio","studio_url":"http://127.0.0.1:8766","environment":"libero-pro","harness":"aspire","model":"codex","tools":"local"}
```

```python
from alpha_agent_sdk import Rigo

rigo = Rigo()
prepared = rigo.evaluation.prepare(
    "aspire.json", task="libero_object_swap:0",
    seeds=range(51, 66), role="task_debugging",
)
report = rigo.evaluation.evaluate(
    "aspire.json", prepared=prepared, seeds=range(1, 51), revision_limits=[0],
)
print(report.summary, report.billing)
```

保留完整准备结果和来源 ID。所有已分配的准备 seed 都要预留，包括未用完的部分。Studio 固定自己的产物与经验库标识。直接管理作业可使用连接相同本机服务的 `StudioClient`。通过 `experiment(id).events(after=cursor)` 恢复读取。运行中断时保留已知证据。用同一请求 ID 和原内容取回已确认结果。

## 选择方法

| 方法 | 准备与执行 | 默认改写额度 |
| --- | --- | --- |
| `agentic_libero` | 在线决策、技能草稿和原场恢复 | 0、2 |
| `capx` | 根据公开执行反馈修复程序 | 0、2，冻结后为 0 |
| `cap` | 生成一次或执行冻结程序 | 0 |
| `aspire` | 目标调试、独立验证、冻结计分 | 0 |
| `rax` | 探索、编译、排练与冻结 | 0 |
| `rax-online` | 使用计分现场观测驱动 Rigo 探索回路 | 0 |
| `sym-ex` | 已由 CAP 审批的 Operator 产物 | 0 |
| `rpent` | 使用已注册模型与工具的 Rigo 规划适配器 | 0 |

这些方法采用研究配置，原生榜单单独报告。固定方法显式请求两组时，用于测量重复性。Debug@0 表示计分现场允许零次可执行改写，之前可以已经进行了目标任务调试。

## 扩展 Harness

通过 `rigo.evaluation.registry.register(Factory)` 注册**工厂**。每个实例使用 `HarnessSpec` 描述自身，通过 `run_episode(episode, model, tools, *, artifact, experience, settings)` 接收公开端口。需要准备阶段时声明 `supports_development` 并实现 `prepare(development, model, tools, *, experience, settings)`。完整签名见 <a href="reference/index.html">SDK 参考</a>。可信注册仅在本宿主生效。第三方插件沿用 v1 隔离 Worker。仿真器和裁判归宿主管理。

调用 `episode.run_policy(artifact, mode="continue")` 在当前 Trial 继续。已经执行过动作后，若需要从同一实测初态运行变更程序，使用 `mode="restart"`。复位消耗时间，保留剩余调用、控制步和改写额度。首次执行建立基线，直接动作后启动新技能也算变更。实际启动变更版本或回滚才扣改写额度。草稿、拒绝和工作笔记消耗提交机会和时间。Agentic Libero 支持 `run_skill(mode)` 和 `recover(cause, goal, tool, args)`。通过 `settings.rsi.max_submissions` 独立限制提交次数，默认与 `max_turns` 一致。计分额度使用顶层 `revision_limits`。

恢复必须保留现场和可执行程序。通过 `episode.recovery(cause=..., goal=...)` 关联失败请求。重试时需要验证相同效果。读取成功和未经验证的执行均无法证明恢复。技能效果不确定时停止，重新观察并规划。零改写额度仍可恢复。重启后旧试次证据失效。

## 阅读报告

- **Development** 需要显式声明，限获知目标前在互斥任务上的通用工作。默认准备角色为 **task_debugging**。首次生成、探索、验证和失败尝试都计入在线时间。`debug_s` 记录反馈驱动的改写和检查。计分耗时在受管执行结束时截止。独立裁判与最终释放 Worker 的耗时另记在 `finalize_s`。
- 每组只计一次任务准备 P，加上累计计分时间 S。除以计分案例数 N 得到平均在线时间，除以自主原生成功数 K 得到每次成功耗时。费用未知或分母为零时对应指标为 null。`episode_*` 单独列出计分现场数据。`rigo.evaluation.billing([report])` 按准备来源和计分 Episode 核对实际费用。
- `continual=True` 为每组保留私有经验分支。Agentic Libero 延续已接受的经验笔记。共享发布仍需独立审阅。分支分化后仍保留分组统计。单集配对还要求当集输入经验、实际初态、模型、工具、产物和控制契约一致。

在[实验探索器](episode.md)本地打开脱敏的 `report.json`。分别检查终止原因、程序执行和任务原生结果。
