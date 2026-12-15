# 策略探索器

v2 用 `episode_id / trial_id / skill_call_id / control_step` 隔离推理流。`continue` 延续现场，`restart` 丢弃动作队列、临时引用和旧观测。旧服务通过带 Trial 身份的技能 ID 隔离。

试用 Classic LIBERO 诊断契约。绿色步数代表允许执行的最长前缀。在 20 Hz 下每步对应 50 ms。示例使用 50% 的分布外风险阈值，仅用于交互教学。

<div class="lab" data-lab="policy"></div>

## 走完一次策略调用

1. 用 `describe()` 查看身份、预处理、必需视角、预测长度和动作表示。
2. 前置钩子检查时效、任务前提及分布外风险（OOD）。不满足时拒绝或补充证据。
3. 打开技能流，使用实际原生控制计数推理。在执行前验证整段预测值。
4. 环境可以缩短前缀。丢弃余下预测并重新观测。后置钩子检查物体关系。
5. 关闭或取消技能流。重置策略历史不会移动或复位环境。

```bash
python examples/policies/diagnostic.py
python examples/policies/replay.py
```

本地诊断用于验证协议或回放。接入真实权重前阅读[学习策略集成](policies.md)。
