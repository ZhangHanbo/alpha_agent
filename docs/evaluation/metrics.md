# 核对评测证据与统计

`alpha.eval.report/v1` 保留统一统计和原生统计。先读 `status`、`mode`、覆盖数和原生错误，再解释成功率。诊断动作正确执行、算法完成回合和环境判定成功是三个不同事件。

| 路径 | 应检查的证据 |
|---|---|
| experiment.json | 输入与实际计划、条件、切分、预算、配置摘要 |
| components.json | Harness、Model、工具顺序与 Schema、来源摘要及可用的运行时身份 |
| cases.jsonl | 预定的任务、初态、角色与预算分组 |
| events.jsonl | 顺序事件。研究模式记录模型用量、工具和恢复，正式模式的逐例真值在原生日志 |
| trials.jsonl | 真实尝试和结果，研究与正式模式按各自协议保留字段 |
| native/ | 研究的 rigo.json，或正式的 manifest.json 和 results.jsonl。已固定的逐步策略另存 policy.json |
| artifacts/、videos/ | 按需生成的冻结产物与录像。测试替身或未提供媒体的后端可为空 |
| report.json | 统一 summary、native_summary、V3 分组和配对、文件散列、报告摘要 |

## 分母

统一统计只把测试角色计入成功分母，预算分组和 Case ID 共同标识案例。每个分组可独立查看。逐次费用则包含调试和失败开销。

| 字段 | 定义 |
|---|---|
| planned | 计划测试案例数 |
| attempted | 至少有一条尝试的案例数 |
| completed | 有有效判分的案例数。研究中有原生布尔判分的自主超时计为已完成失败，服务异常缺少有效判分时不计完成 |
| successful | 成功案例数。成功要求原生成功且满足执行终态 |
| invalid、missing | 已尝试但没有有效结果的数量、未尝试数量 |
| coverage | completed / planned |
| completed_sr | successful / completed |
| planned_success_lower_bound | successful / planned |
| macro_sr | 先对有完成记录的每个任务计算成功率，按任务等权平均 |
| completed_sr_ci95 | 已完成案例的二项比例 Wilson 95% 区间 |
| official_sr | 仅当完整原生记录有效、可比且覆盖完整时投影原生成绩。其余为 null |

分母为零时相应比值为 null。计划两例，一例成功，另一例在推理时中断，只有一次有效判分。此时完成成功率为 100%，覆盖率和计划成功率下界均为 50%。报告要同时给出这三个数字。重复尝试保留顺序，同一研究案例采用第一次有效判分。后来的成功不会抹去早先已判定的失败。正式评测严格按原生尝试规则处理。

V3 的 Overall SR 使用实际发生的调试与测试回合，Test SR 使用实际测试回合，端到端成功率的分母是计划测试数。无调试的直接成功率与预算匹配后的测试率请查原生分组、pairs 以及 native/rigo.json。缺失判分或记录不全可能导致原生值为空或不可排名。HIVE 训练诊断的 attempts 和独立案例计数仅用于训练分析。

`online_s`、`controls`、输入输出 token、`cost_usd` 和恢复次数及步数按可用证据汇总。未知费用保留 null。恢复质量应结合原生恢复记录里的原因、目标、验证结果、额外时间与控制成本分析。动作调用成功本身不能证明恢复。跨任务或同一任务的相关重复样本不能把 Wilson 区间解释成跨任务泛化保证。

## 研究模式在线成本

| 字段 | 口径 |
|---|---|
| `trial_execution_s`、`trial_execution_usd` | 有记录的调试和测试 Trial 执行小计 |
| `task_overhead_s`、`task_overhead_usd` | Trial 之外的搜索、编译、分析和经验更新 |
| `total_online_s`、`total_online_usd` | 执行小计与跨 Trial 开销之和。缺少对应口径的证据时为 null |
| `experience_update_s` | 经验更新用时，已计入跨 Trial 开销 |
| `mean_online_s_per_trial` | 总在线秒数除以实际 Trial 数量 |

兼容字段保留原口径。`alpha.eval.report/v1` 的 `summary.online_s` 与 `summary.cost_usd` 是逐次执行小计，V3 的 `summary.online_s` 是平均每次执行的完整在线秒数。比较部署总成本时，请统一使用 `total_online_s` 与 `total_online_usd`。只有一次研究组时可直接查看 `native_summary`，多个预算组请分别查看 `groups`。

## 离线复核和比较

```python
from alpha_agent_sdk import Rigo

service = Rigo().evaluation
a = "evidence/native/demo_one-demo_left-base"
b = "evidence/native/demo_one-demo_right-base"
print(service.verify(a).summary.to_dict())
print(service.compare(a, b).to_dict())
print(service.compare(a, b, variables=["model"]).to_dict())
```

`verify` 校验摘要、清单中的文件、输入和实际记录，重算计数。完整正式结果另经匹配的 Gym 校验原生清单、逐例顺序、初态、分组和终局汇总。摘要能发现不一致，不能证明作者身份。请在独立可信位置保存原始摘要。

`compare` 列出条件和组件差异。仅对同模式、同后端与环境身份、同初态及控制条件、同预算和学习条件、完整覆盖的案例配对。默认不允许任何未声明的组件差异。用 `variables` 明确声明 `harness`、`settings`、`model`、`tools`、`experience` 或 `artifact` 中计划改变的项目。检查 `conditions_changed`、`components_changed`、`undeclared_changes` 和 `missing_evidence`。模型、工具、实际初态、控制契约或初始经验缺少可核验身份，或有效覆盖不完整时，研究成绩无法配对。右减左的平均差值以及 gains 和 losses 使用相同 Case。只有两次均有合格原生成绩才允许正式比较。发布正式排名时还需遵循对应 benchmark 的赛道规定。

发生中断时保留原目录与事件日志，在新目录重新评测并分别核算。本地 CAP 的显式请求 ID 和组合入口 UUID `host_run_id` 保存在 `cap.state/.requests`，默认目录为 `~/.local/state/cap-harness/.requests`，跨工作目录生效。AlphaGym V3 原生请求使用工作目录下的 `outputs/evaluation/.requests`，其组合入口使用输出目录同级的 `.requests`。相同 ID 和配置只能读取已封存且复核通过的报告，配置漂移或缺少最终报告会拒绝再次派发。统一入口不会自动重发执行状态未知的动作，也不会把两个部分运行拼接成正式成绩。
