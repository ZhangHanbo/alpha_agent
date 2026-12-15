# Alpha Gym 评测协议

`alpha.eval/v1` 约束实验输入和输出。实际初态、动作、终止和计分由选中的 Gym 协议决定。通用入口和示例见[完整基准实操](benchmark.md)。

| 环境名 | 协议 | 允许的筛选及完整规模 | 原生动作 |
| --- | --- | --- | --- |
| `dual_franka` | `franka_dual_pnp_compose/v1` | 必须显式选 `split: dev` 或 `eval`，分别为 120、1,200 回合 | 18 维双臂关节位置、夹爪宽度与力 |
| `libero_classic` | `libero_classic/v1` | 可按 `suite` 分组，全集 130 × 50 个保存初态 | 7 维归一化增量，世界坐标 |
| `libero_pro` | `libero_pro/v1` | `suite` 和 `perturbation` 可交叉选择，全集 160 × 50 | 7 维 OSC 增量，世界坐标 |
| `robocasa365` | `robocasa365/v1` | `task_set` 默认 `all_tasks`，`split` 默认 `target`，另可选 `pretrain`。每个完整 split 为 317 × 50 | 12 维归一化控制，底座坐标 |
| `behavior_1k` | `behavior_1k/2026` | 仅 `public_test`，100 × 10，实例 0 至 9 | 23 维 R1Pro 原生关节控制 |

两个 LIBERO 协议使用保存的初态，固定种子 0。Classic 支持 `spatial`、`object`、`goal`、`"10"`、`"90"`，Pro 支持前四个套件以及 `position`、`task`、`object`、`language` 扰动。数字套件在 YAML 中要加引号。RoboCasa 的任务集合与厨房场景池是两个独立选择，48 个探索任务缺少正式时限。BEHAVIOR 探索目录中额外的公开实例和训练实例不计入正式集。

## 离线核对五套协议

以下 Python 仅枚举，既不导入策略也不启动模拟器。`cohorts.plan` 返回完整计划，不需要任何 worker 地址。

```python
from alpha_gym.evaluation import cohorts

selections = [
    ("franka_dual_pnp_compose/v1", {"split": "dev"}, 120),
    ("franka_dual_pnp_compose/v1", {"split": "eval"}, 1200),
    ("libero_classic/v1", {"suite": "spatial"}, 500),
    ("libero_pro/v1", {"suite": "goal", "perturbation": "task"}, 500),
    ("robocasa365/v1", {"task_set": "target50", "split": "target"}, 2500),
    ("robocasa365/v1", {"task_set": "target50", "split": "pretrain"}, 2500),
    ("behavior_1k/2026", {"split": "public_test"}, 1000),
]
for protocol, filters, count in selections:
    plan = cohorts.plan(protocol, **filters)
    ids = {case["case_id"] for case in plan["cases"]}
    assert len(ids) == len(plan["cases"]) == count
    print(plan["name"], protocol, plan["cohort"], len(ids))
```

将任一行的 `name`、`protocol` 和展开后的 `cohort` 写入实验的 `environment`。例如 RoboCasa 可以这样选择预训练场景池。

```yaml
environment:
  name: robocasa365
  protocol: robocasa365/v1
  task_set: target50
  split: pretrain
evaluation:
  mode: benchmark
```

每套外部协议都需要对应模拟器及其固定数据版本。Rigo 在当前 Python 进程内调用 Gym 的原生评测器。对不兼容的运行时分别安装宿主与相应依赖。每个本地外部任务预检一个代表实例，执行时逐个核验实际 reset。预检无法替代正式运行。

## BEHAVIOR 的本机 worker 映射

使用安装了 `alpha-gym[remote]` 的环境。由部署者提供 UTF-8 JSON 对象，键为 `<task_id>/public_test/<instance>`，值为该实例的受信任 gRPC 端点。以下仅展示一项。

```json
{"assembling_gift_baskets/public_test/0": "127.0.0.1:55000"}
```

必须覆盖全部 1,000 个键。可以在本机生成空白模板并由调度器填入实际端点。空字符串会被预检拒绝。映射文件与工作进程由部署者管理，禁止把地址、凭据或 Python 模块路径嵌入便携实验配置。

```bash
export ALPHA_GYM_BEHAVIOR_WORKERS="$PWD/workers.local.json"
python - <<'PY'
import json
import os
from pathlib import Path
from alpha_gym.evaluation import cohorts

rows = cohorts.plan("behavior_1k/2026")["cases"]
keys = {f"{r['task_id']}/{r['split']}/{r['instance']}": "" for r in rows}
assert len(keys) == 1000
with Path(os.environ["ALPHA_GYM_BEHAVIOR_WORKERS"]).open("x") as stream:
    json.dump(keys, stream, indent=2)
PY
```

预检只验证本机映射的覆盖范围。运行时原生客户端连接对应 worker，核对版本、任务、实例、场景、相机和动作描述。请在可信网络内使用。原生评测器对每个案例只尝试一次。

## 资格与解释

- 给策略的输入限于 `instruction`、`proprioception` 和 `cameras[name]["rgb"]`。`info` 为空。动作规格以每次传入的 `spec` 为准。策略代码与宿主同进程，必须受信任。
- Franka 保持固定相机、位置控制和 20,000 步上限。原生资格检查绑定源码、引擎和每个初态。置信区间按家族内完整程序重采样。对外比较引用原生 `families`、`overall` 与 `comparable` 字段。
- 外部基准按原生任务时限结束。完整清单包含评测器源码摘要和有序案例。按 `groups` 查看任务、套件或场景维度的原生统计。运行错误仍保留在原生分母中。
- 正式模式拒绝自选 `task`、`instance`、`seed`、`trials`、`max_controls`、`success` 等覆盖字段。中断后保存证据，另建完整尝试。不得拼接不同运行的成功片段。
