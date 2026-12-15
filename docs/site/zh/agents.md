# Harness 适配器

本页原有接口用于 **v1 部署**。仿真研究通过 [Harness v2 评测](experiments.md) 使用独立的准备、计分和经验管理流程。

通过 `harness.kind` 选择已安装的适配器，先查看 `registry.describe_harness(kind)`。这些适配器将算法决策循环接入 Rigo。复现论文还需对齐数据、提示词、工具和预算。

| 适配器 | 工作流 | 示例配置 |
| --- | --- | --- |
| Agentic Libero · `agentic_libero` | 根据当前观测与回执提议结构化调用，可选 [RSI](rsi.md) 限于本次尝试 | Franka 使用 `matched-arm` |
| CaP · `cap` | 生成 Python 策略，递归补齐缺少的辅助函数 | `cap.franka` |
| CaP-X · `capx` | 在同一初始状态下根据 RGB 和执行反馈修复代码 | `capx.m2` |
| RAX · `rax` | 调用工具探索、编译程序、独立演练 | `rax.libero-pro` |
| ASPIRE · `aspire` | 跨开发尝试修订，在独立案例中验证并冻结 | `aspire.cap` |

## 可选的 RPent 路径

RPent 保留自己的规划器与模型生命周期。将含 `rigo_config` 和 `method` 的配置交给 `rigo eval --config`。它有独立适配器，不在上述五个 `harness.kind` 值内。

## 比较前检查

程序类适配器依赖操作系统沙箱和受限工具通道。确认环境支持所选工具配置。冻结方法需核对准备证据与摘要。单独报告准备开销与评测回合数。
