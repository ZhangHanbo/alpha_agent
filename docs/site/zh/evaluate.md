# 组件对照与数据采集

本页原有接口用于 **v1 部署**。仿真研究通过 [Harness v2 评测](experiments.md) 使用独立的准备、计分和经验管理流程。

使用 `Rigo.matrix` 定义开发集对照。每行只替换 Harness、基模或工具集之一。固定环境、案例顺序、复位证据、预算和评分契约。

## Franka 配对示例

| 组别 | 相对于 A 的单项变化 |
| --- | --- |
| A | `agentic_libero`、`commercial-vlm`、`matched-arm` |
| B | 替换为 `capx` |
| C | 使用固定版本的 `qwen3.5-4b` |
| D | 在工具中加入 `plan_motion` |

用 `rigo --local ../rigo.local.json matrix --dry-run --output ../runs/plan` 查看矩阵。在付费推理前检查阻塞项。逐案例对照回执、原生判定、控制步数、耗时与模型用量。复位证据缺失或不匹配会使配对无效。两个开发案例仅适合链路自测，无法推算部署成功率。

## 采集演示

使用独立的训练配置和 `Rigo.collect`。保存尝试记录与拒绝原因。教师轨迹入库前检查显式结束、原生任务成功及重新仿真的一致性。评测案例应与训练隔离。参见 `examples/evaluation/`。
