# 仿真任务与基准

先发现可用的环境族。注册表中出现名称只表示已登记，原生运行时、许可和资产可能仍需准备。

```python
from alpha_agent_sdk import environments as envs

print(envs.list_envs())
print(envs.list_tasks("playground.franka"))
spec = envs.preflight("playground.franka", task="block_transfer")
print(spec.checked)
```

| 环境族 | 应核对的配置 |
| --- | --- |
| `playground.franka` | 双 Franka、方块交接或组合任务、控制模式 |
| `playground.flexiv` | 双 Flexiv、T08 资产与规划依赖 |
| `playground.autolife` | 已启动的远端仿真服务与场景 |
| `benchmark.libero` / `benchmark.libero_pro` | 区分 Classic 与 Pro 的任务目录、动作和图像约定 |
| `benchmark.behavior_1k` / `benchmark.robocasa365` | 原生资产、任务划分和专用 Worker |

## 增加仿真

`checked=catalog` 表示确认已登记，`native_case` 表示适配器已核对具体案例。增加自研预设可使用 AlphaGym 的 `register_playground_preset`。新增基准需实现原生适配器，声明环境能力、复位身份、动作规范和终止语义，保留 `step` 返回的奖励、自然终止与外部截断。

使用固定种子、合法保持指令和错误格式动作测试。若状态转移结果未知，避免直接重试。真实观测使用单独的[工位接入](hardware.md)。
