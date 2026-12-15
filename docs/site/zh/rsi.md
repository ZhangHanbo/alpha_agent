# Episode 内的 RSI

本页原有接口用于 **v1 部署**。仿真研究通过 [Harness v2 评测](experiments.md) 使用独立的准备、计分和经验管理流程。

默认 Harness 可以在仿真过程中有限地修订自身的决策状态。修订次数默认为零。将以下对象放入 `harness` 字段，即可明确设置两次提交机会。

```json
{
  "kind": "agentic_libero",
  "settings": {
    "rsi": {
      "max_revisions_per_episode": 2,
      "editable": ["task_plan", "experience_prompt", "skill_program"],
      "promotion": "independent_review"
    }
  }
}
```

## 哪些操作计入次数

提交时记录作为依据的失败回执、候选内容、摘要和处理决定。拒绝、格式错误、回滚各消耗一次。上限为二时，第一次被拒、第二次被接受后便不再有回滚额度。

## 什么可以生效

技能程序是由一至八个已批准工具调用组成的声明式序列。验证器在隔离环境中核对程序、绑定与预算。仿真中候选通过验证后，仍需显式选择 `run_skill` 才会执行。回滚通过当前 Episode 内的历史摘要定位版本。

Harness 无权改写安全检查、评测逻辑、模型权重或预算。跨 Episode 复用经验需独立审阅。真机模式仍阻止激活。核对 `method.json` 和实际工具回执，可区分候选方案与已执行动作。
