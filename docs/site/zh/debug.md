# Console 与可视化工具

选择离故障边界最近的界面。切换界面前先记下运行 ID、案例 ID 和当前观测。

```bash
rigo --local ../rigo.local.json console --runs ../runs --no-browser
```

| 界面 | 查看内容 | 使用边界 |
| --- | --- | --- |
| Rigo Console | Experiments 预览、插件摘要、逐步批准和归档 Bundle | 本机认证界面。自定义托管运行使用 `rigo eval`。 |
| Agent Studio | 决策时间线、RSI 候选、回执和回滚证据 | 查看归档候选不会激活该候选 |
| AlphaGym Dashboard | 环境选择、相机图像和原生动作契约 | 交互控制可能推进仿真 |
| Viser | 坐标轴、相对位姿、相机视锥和点云 | 另行核对单位与变换时间戳 |
| Grasp Demo | 候选 ID、分数、接触点与可见性 | 高分无法证明抓取已成功 |

## 沿故障定位

缺少抓取候选时先看提供方演示。坐标不一致时先查看三维视图。绑定调用被拒时在 Console 中核对证据。审查归档时让控制面板保持与真机断开。各工程可选的前端需分别部署。
