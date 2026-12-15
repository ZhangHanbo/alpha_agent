# 从一个任务开始研究评测

从[安装与配置](../experiment-config.md)准备配对安装及演示插件。先验证一次不调用外部服务的实验，再逐个替换组件。新契约一次选择一个任务。多任务扫描可使用外层循环，每个任务保留独立目录。已有的多任务 V3 实验继续使用原入口。

## 选题和初态

先向安装的 Gym 查询环境、任务和初态。下面只读取目录。

```python
import alpha_gym as gym

for name in gym.list_envs():
    print(name, gym.list_tasks(name)[:3])
first = next(gym.iter_cases("dual_franka", task="block_transfer", scope="selected"))
print(first.record())
```

- 选一个公开任务，将名称填入 `environment.name` 和 `environment.task`。任务支持实例时，`scope="all"` 展开所有有效初态。用 `environment.env_options` 传入该任务接受的实验参数。指定单个实例时将 `trials` 设为 1。
- 查看 `plan.tasks[0].test_cases` 的实际 ID。需要固定测试集时把相应的 ID 按顺序放入 `environment.test_case_ids`。同理可指定 `debug_case_ids`。不要把目录行号、原生种子和 Rigo case ID 混用。选题数量超过独立初态数时改用可用案例数。
- 对 `dual_franka/block_transfer`，Rigo 保留历史 Relay 初态池。例子使用 `relay-10000-left_to_right-nominal`。Gym 单独解析的默认 seed 0 属于另一个初态。按实际 `reset_digest` 识别相同场景。
- `evaluation_workers.<环境>.env_options` 只配置 endpoint、timeout、reset_timeout、source_root、config_root、robosuite_root 等部署选项。实验文件无法覆盖这些值。Worker、权重和权限由本机管理员管理。

| 环境 | 先确认什么 | 正式路径 |
|---|---|---|
| dual_franka | PyBullet、关节或笛卡尔控制、手臂方向 | 仅 Composition 协议 |
| dual_flexiv | PyBullet、任务预设、支持的原语 | 研究 |
| autolife | 对应 Worker、场景实例及运行时 | 研究 |
| libero_classic | LIBERO 资产、保存的初态、相机朝向、7 维动作 | Classic |
| libero_pro | 任务扰动变体、已安装的仿真依赖及初态 | Pro |
| robocasa365 | 厨房资产、场景划分、原生动作 | 带时限的协议任务 |
| behavior_1k | 远程仿真 Worker、GPU、场景与动作契约 | 2026 公开集 |

目录可用仅表明能解析任务。实际执行还需要可用的仿真环境、匹配的工具与资源。Studio 的本地 `libero-pro` 和 `robocasa` Worker 采用各自的任务标识和控制契约。

## 从预检到执行

```python
from alpha_agent_sdk import Rigo

job = Rigo().evaluation
config = "experiment.yaml"
plan = job.plan(config)
print(plan.tasks[0].test_cases)
ready = job.preflight(config)
print(ready.components.toolset, ready.plan.limits)
result = job.evaluate(config, output="outputs/research-01",
                      expected_config_digest=ready.plan.config_digest)
print(result.status, result.summary.coverage, result.summary.completed_sr)
job.verify("outputs/research-01")
```

1. `plan` 读取配置、已授权插件描述、静态能力和 Case。可调用本地目录解释器。模型构造器可能检查本机凭据是否存在。这里不会启动仿真实例或发推理请求。
2. `preflight` 重新解析配置和能力，并打开 Worker 做本地检查。新 Gym 在工作进程里检查选定案例和依赖，不执行 reset。选择 HIVE 时校验对应的协议和本机设置。需要在线探测模型时显式使用 `probe=True`，外部服务可能计费。
3. `evaluate` 再做一次预检。提交上一次的 `config_digest` 可拒绝部署或配置变化。执行过程中通过 `emit(kind, data)` 接收事件，传入 `cancelled=lambda: stop_event.is_set()` 请求协作式取消。正在等待的外部调用还受其自身超时约束。
4. 回合结束后核验原生结果、回执、控制数和录像。读取[统计说明](metrics.md)再比较两个实验。

## 预算和冻结

`profile: direct` 关闭调试。方法需要调试时，显式指定 `max_debug_trials` 和 `trials`。先在独立调试布局准备策略，冻结 artifact 与经验，再于未见过的初态测试。仅成功完成、符合规则的更新有资格进入后续分支。重置时校验实际初态，避免不同 ID 指向相同布局。每个测试重新创建 Harness 和工厂注册的工具。

按调试预算比较时，在支持调试的方法上使用以下片段。调试与测试的逻辑调用、物理控制和模型调用分别计量。

```yaml
evaluation:
  mode: research
  profile: budget_matched
  budgets: [0, 1, 3]
  max_debug_trials: 3
  trials: 5
  max_controls: 1000
  max_calls: 64
```

默认测试使用冻结策略。持续学习必须由方法支持并显式指定 `continual: true`。需要顺序学习时再设 `sequential: true`。不同学习设置分别报告。既有 V3 的多任务经验分支规则仍然生效。

## HIVE 工具

Classic 上用 `policy_only`、`model: null` 和 `toolset: [hive_pi05_libero]`。策略身份及上限放入本机 `evaluation_workers.libero_classic.hive_pi`，包含 `protocol`、回环 `endpoint`、完整 `expected_metadata` 和 `max_chunk_controls`。配套的 hive_smoke.py 使用临时的本地服务生成合成握手。研究模式中选择 RAX Online 和能发函数调用的视觉模型后，仍可选择同一工具。它每次只执行允许的前缀，下一次从新观测预测。Franka 使用独立的 `hive_franka` 工具和[正式逐步接口](benchmark.md)。两种策略的观测、控制维度和图像预处理不同。
