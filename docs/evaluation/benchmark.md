# 用 alpha.eval/v1 跑完整基准

正式模式由 Alpha Gym 选择全部初态、执行控制循环并评分。Rigo 负责绑定策略、保存计划和整理结果。单题调试、调参、带额外观测的工具实验请使用 `evaluation.mode: research`。先看[五套协议与评测边界](protocols.md)，按任务安装原生运行时。

## 离线核对计划

以下示例假设已安装配套的 `alpha-agent-sdk[evaluation]`、宿主和 Alpha Gym 1.0.0 开发版 wheel，且 Gym 提供 `alpha_gym.evaluation.cohorts`。旧版 `host` 依赖集固定了历史版本的 Gym。所有命令使用同一环境里的 `rigo` 和 `python`。

```bash
cat > franka-dev.yaml <<'YAML'
contract: alpha.eval/v1
agent:
  harness: policy_only
  model: null
  toolset: [hive_franka]
environment:
  name: dual_franka
  protocol: franka_dual_pnp_compose/v1
  split: dev
evaluation:
  mode: benchmark
YAML
rigo eval --config franka-dev.yaml --dry-run > plan.json
python - <<'PY'
import json
from pathlib import Path

plan = json.loads(Path("plan.json").read_text())
ids = [c["case_id"] for c in plan["cases"]]
assert len(ids) == len(set(ids)) == 120
print(plan["protocol"], plan["split"], plan["manifest_sha256"], ids[0])
PY
```

`--dry-run` 只生成计划。开发集包含 24 个程序，每个程序 5 个场景。完成开发、固定策略和推理参数后，改为 `split: eval` 得到另一个包含 1,200 个场景的计划。两个结果应分开报告。

## 预检与运行

准备可信的本机 HIVE 服务和同版本客户端。服务需要支持 Dual Franka 的 18 维关节位置动作。将 `RIGO_HIVE_FRANKA_URL` 指向本机服务，按部署设置 `RIGO_HIVE_FRANKA_METADATA` 为固定的模型描述 JSON 路径。预检查验本地配置与 Gym 引擎。实际策略在调用时握手，预检通过仍可能遇到服务故障。服务地址留在部署层。

```bash
rigo eval --config franka-dev.yaml --preflight > readiness.json
# 以下命令启动整个 dev 集。为每次尝试使用新目录。
rigo eval --config franka-dev.yaml --output outputs/franka-dev-01
```

同一流程也可以通过 SDK 执行。下面保留正式执行语句为注释，避免重复启动。

```python
from alpha_agent_sdk import Rigo

service = Rigo().evaluation
plan = service.plan("franka-dev.yaml")
print(len(plan.cases), plan.protocol)
print(service.preflight("franka-dev.yaml").ready)
# report = service.evaluate("franka-dev.yaml", output="outputs/franka-dev-02")
```

## 接入自己的逐步策略

注册受信任的 V3 harness。正式模式要求 `HarnessSpecV3.supports_step=True` 和 `step_policy(model, tools)`。返回的可调用对象每次收到 `(sensors, {}, spec)`，只返回一条原生控制向量。有内部状态的策略应实现无参 `reset()`，每回合清空缓存。原生评测器决定何时停止。外部工具若被选入正式模式，同样需要 `step_policy` 能力。

以下示例可在未安装 LIBERO 模拟器时核对接线。它只为两种 LIBERO 提供静止动作基线，实际评测应换成固定版本策略。工具列表为空时无需额外插件。

```python
from alpha_agent_sdk import HarnessSpecV3, Rigo


class DeltaBaseline:
    def describe(self):
        return HarnessSpecV3(
            "delta_baseline", "1.0", supports_step=True, experience_format="none",
            supported_environments=("libero_classic", "libero_pro"),
        )

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        raise ValueError("This example supports benchmark mode only")

    def step_policy(self, model, tools):
        def act(sensors, info, spec):
            if tuple(spec.shape) != (7,) or info:
                raise ValueError("Expected the LIBERO evaluation contract")
            return [0.0] * 7
        return act


sdk = Rigo()
sdk.registry.register_harness("delta_baseline", DeltaBaseline)
config = {
    "contract": "alpha.eval/v1",
    "agent": {"harness": "delta_baseline", "model": None, "toolset": []},
    "environment": {"name": "libero_classic", "protocol": "libero_classic/v1",
                    "suite": "spatial"},
    "evaluation": {"mode": "benchmark"},
}
assert len(sdk.evaluation.plan(config).cases) == 500
# sdk.evaluation.preflight(config)
# sdk.evaluation.evaluate(config, output="outputs/libero-spatial-01")
```

进程内注册只影响这个 `Rigo` 实例。CLI 使用已安装且获信任的入口点。更换环境时必须同时提供兼容的动作契约。当前内置 `hive_pi05_libero` 依赖研究模式的控制前缀接口，不能直接作为 LIBERO 正式策略。

## 取消长任务

SDK 的 `evaluate(..., cancelled=stop_requested)` 接受一个无参回调。返回真值时，宿主在回合重置或策略推理边界停止。阻塞中的原生调用仍需返回。已开始但缺少 `result` 的尝试标记为 `completed=false`，`success` 和 `controls` 为 `null`。尚未开始的案例只存在于计划中。取消的实验保留原始日志，统一报告没有正式成功率。用户主动触发的 `KeyboardInterrupt` 会向上传播。

## 审核输出

- `native/manifest.json` 保存 Franka 资格清单原始字节或外部协议的完整冻结清单。
- `native/results.jsonl` 保存原生 `run → (start → result) × N → summary`。中断时保留已写入的前缀，不自动重试。
- `trials.jsonl` 记录每个案例的 `case_id`、`completed`、`success` 和 `controls`。普通任务失败和有效超时均可产生完整的原生结论。运行错误保留为未完成。
- `report.json` 中的 `native_summary` 保留原生统计。完整、无错误、通过资格比较时，`summary.official_sr` 才能引用原生成功率。`0.0` 是有效结果。空值、缺失末尾摘要或只有计划时不得报告正式分数。

```python
import json
from pathlib import Path

root = Path("outputs/franka-dev-01")
report = json.loads((root / "report.json").read_text())
with (root / "native/results.jsonl").open() as stream:
    last = None
    for line in stream:
        last = json.loads(line)
assert last and last["type"] == "summary" and report["native_summary"] == last
score = report["summary"]["official_sr"]
if score is None:
    raise RuntimeError("Check coverage, native errors and qualification")
assert score == last["overall"]["success_rate"]
print(score)
```

## 离线核验原生结果

运行 `Rigo().evaluation.verify("outputs/franka-dev-01")` 校验文件、冻结条件、原生记录和统一统计。正式任务未中断时，Gym 从配套版本的目录重建完整清单，核对每个开始和结果、初态及原生分组统计。校验不能证明记录作者身份，原始摘要应另行保存。

配套 step_smoke.py 通过 SDK 显式注册一个无模型的保持姿态策略。首步由 Gym 在仿真中执行。第二次请求时设置取消标志，宿主在执行前丢弃本次返回值。它不修改总案例数、时限和原生判分。只有开始记录的案例贡献一次尝试，完成数为零，正式分数为空。
