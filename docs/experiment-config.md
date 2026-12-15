# 运行可移植实验

实验接受 YAML 或 JSON。下面的示例使用配套示例包。激活已安装本地配对 wheel 的 Python 3.11 环境，在启动宿主前设好授权名单。

```bash
export RIGO_TRUSTED_HARNESSES_V3=demo_one,demo_step
export RIGO_TRUSTED_MODELS_V1=demo_left,demo_right
export RIGO_TRUSTED_TOOLS_V1=camera_inventory,open_gripper
cat > experiment.yaml <<'YAML'
contract: alpha.eval/v1
agent:
  harness: demo_one
  model: demo_left
  toolset: [gripper_set, camera_inventory, open_gripper]
environment:
  name: dual_franka
  task: block_transfer
evaluation:
  mode: research
  trials: 1
  max_calls: 8
  max_controls: 100
YAML
rigo eval --config experiment.yaml --dry-run
rigo eval --config experiment.yaml --preflight
rigo eval --config experiment.yaml --output outputs/first
```

Python 入口使用同一个配置。运行时为每次实验分配空目录，已有目录不会被覆盖。

```python
from alpha_agent_sdk import Rigo
rigo = Rigo()
print([s.name for s in rigo.evaluation.harnesses()])
print(rigo.registry.models())
print([t.name for t in rigo.registry.tools()])
job = rigo.evaluation
plan = job.plan("experiment.yaml")
check = job.preflight("experiment.yaml")
report = job.evaluate("experiment.yaml", output="outputs/second",
                      expected_config_digest=check.plan.config_digest)
print(report.summary.to_dict())
job.verify("outputs/second")
```

- `agent.harness` 必填。算法参数通过 `agent.settings` 提交，按插件的 Schema 校验。只对需要时提供 `artifact` 或 `experience` 的本地注册名。
- `agent.model` 填注册名称。只允许声明不需要模型或使用兼容冻结产物的方法填 `null`。
- `agent.toolset` 必须是唯一名称组成的有序列表。`[]` 明确禁止所有工具调用。未注册、重名、缺能力或不受当前后端支持都会报错。
- `environment` 选择任务及初态。同一份 AlphaGym 配置可用 SDK、CLI 或 Studio 运行。Studio 独有的 `libero-pro` 和 `robocasa` 名称选择 Studio 本地仿真，需经 Studio 服务。AlphaGym 的 ID 为 `libero_pro` 和 `robocasa365`。
- `evaluation.trials` 映射为 V3 的 `num_test_trials`，省略时采用方法默认值。控制和工具调用默认上限分别为 1000 与 64。时长单位为秒。正式模式只接受 `mode: benchmark`，固定案例和预算由协议给出。

本机配置使用 `RIGO_LOCAL_CONFIG` 或 `Rigo(local=...)`。源码模式需配置 `alphagym_root`、`alphagym_python` 和完整的 `alphagym_source_commit`。开发树允许脏文件时要在本机显式启用 `alphagym_allow_dirty` 并保留摘要。研究用服务由 `evaluation_workers.<环境名>` 或 `evaluation_providers` 提供，具体部署参数留在本机。配对安装时使用构建期生成的 Gym 版本和内容校验值。历史离线发行的 `host` extra 保留旧版本，新实验采用同批本地 wheel 的 `evaluation` extra。
