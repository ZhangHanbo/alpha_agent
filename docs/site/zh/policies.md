# 学习策略适配器

学习策略在工具之后提出候选动作。使用张量前先核对输出类型、机器人构型、坐标系、训练域和执行权归属。

| 示例 | 输出与现有边界 |
| --- | --- |
| ContactDiffusion FetchBench | 回放光学坐标系中的 `GraspCandidates`、评分与成对接触点。空列表表示无候选，仍需单独检查可行性。 |
| Visibility-Awared Mobile Grasping | 回放桥接使用 `world_from_camera` 将光学位姿变换到世界坐标系，并保留候选顺序。在线使用前需核对标定与控制器绑定。 |
| UMI-Field PushT | 回放世界坐标系中的 `TargetPose`，朝向为 xyzw。下一个目标需要新的观测。 |
| π0.5 LIBERO | `ActionChunk` 包含十个归一化七维动作，20 Hz，每次最多执行五步。诊断端点不含学习权重。 |
| NMX | HIVE 数据配方按右臂、左臂排列相对 TCP、旋转列和宽度，采样为 30 Hz。独立训练的 NMX VLA 需要自己的身份和时序适配。 |
| Noe0 / WAM | 未绑定的提供方视为不可用。保留接口名无法证明已支持推理。 |

## 检查部署

从 `examples/policies/diagnostic.py` 开始。使用独立固定的元数据核对握手，包括诊断标记与检查点摘要。诊断路径仅测试协议。学习策略性能需与回放和诊断证据分开报告。

## 按 Trial 隔离推理状态

在[仿真评测](experiments.md)中，使用 `policy.open(episode_id, skill_call_id, trial_id=trial_id)` 绑定本次技能。把当前观测及单调控制步传给 `policy.infer(observation, control_step=step, trial_id=trial_id)`。相同请求的重发应返回原预测。不要把旧观测或剩余动作带入新 Trial。

`continue` 保留 Trial 和现场。执行 `restart` 后关闭旧技能流，重新取得观测和临时目标引用，使用新的 Trial ID。Episode 的调用、控制步、时间和改写预算继续累积。握手未声明 `supports_trial_id` 的旧服务沿用 Episode ID，SDK 将 Trial 身份编码到唯一的技能调用 ID 中。策略只返回预测，执行前缀由宿主控制。
