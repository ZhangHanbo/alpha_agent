# 工程地图

先从公开 SDK 定位问题，再沿证据找到负责该行为的仓库。使用 SDK 不要求把多个源码仓库按固定目录并排放置。

| 工程 | 职责 | 优先查看 |
| --- | --- | --- |
| `alpha_agent` | `alpha_agent_sdk`、Rigo 生命周期、工具验证、评测与 Console | `sdk/alpha_agent_sdk`、`examples/` |
| `agentic-on-liberopro` | CAP 运行时、原生方法、Studio 和 CAP 工位 | `cap_harness.hosted` 与 CAP 服务描述 |
| `alpha_gym` | 自研任务与基准接口、复位、原生动作和评分 | `alpha_gym.envs`、环境描述 |
| `alpha_policy` | HIVE 学习策略契约、回放适配器、推理服务 | `hive.learned`、策略元数据 |

## 定位一次差异

发现工具缺失时，先比较注册表和 Episode 实际绑定的工具，再核对环境能力及提供方身份。工具已执行而评分仍为零时，分别查看后置条件和任务评估器。

第三方算法和基准有各自的资产与许可要求。[Harness 集成](agents.md)与[策略集成](policies.md)分别说明回放支持和部署条件。

## 从公共接口追到源码

| 模块 | 输入 → 输出 | 实现位置 |
| --- | --- | --- |
| SDK 门面 | Python 配置或 JSON 路径 → 计划、结果、录制 | `sdk/alpha_agent_sdk/host/`、`recordings.py` |
| 类型与插件 | 公开视图 → 结构化提议 | `sdk/alpha_agent_sdk/{contracts,plugins}/` |
| Rigo 宿主 | 解析后的组件与案例 → 有预算的会话 | `alpha_agent/rigo/interfaces/sdk/`、`app/`、`configs/` |
| 推理 | 图文与工具定义 → 决策与用量 | `alpha_agent/rigo/drivers/`、`interfaces/transports/model/` |
| 授权与动作 | 调用和观测 ID → 拒绝、预览或执行回执 | `alpha_agent/rigo/runtime/{session,tools,verify,worker}/` |
| 评测与训练 | 原生结果和轨迹 → 分区评测、可采纳样本 | `alpha_agent/rigo/{eval,recording,learn,experiments}/` |
| 跨仓实现 | 端口和方法配置 → 决策、程序或预测 | `alpha_agent/integrations/`、`cap_harness/hosted/`、`hive/learned` |
| 仿真边界 | 环境 ID、任务、原生动作 → 观测与原生得分 | `alpha_agent/rigo/backends/`、`alpha_gym/envs/` |
| 抓取调试 | 候选、相机变换 → 规划和可视化证据 | 独立的 `Visibility-Awared-Mobile-Grasping` 工程，个人分支 `dev_hanbo` |
| 发行和验证 | 源版本、依赖锁和示例 → 安装目录与校验清单 | `release/`、`scripts/`、`tests/`、`.github/workflows/` |

宿主内的 `contracts/` 保存传输协议，`core/` 提供摘要和来源校验。扩展作者从 <a href="reference/index.html">SDK 类型索引</a> 导入。已有的 `alpha_agent.agent` 与 `alpha_agent.harness` 保留兼容入口。

## 从案例到证据

`preview` 冻结组件信息和案例顺序。运行阶段先准备 Harness，按案例开启一个独立的仿真会话，原生评分和回执写入 `episodes/00000/` 等子目录。用 <a href="reference/api/Episode.html">Episode 接口</a> 接管决策循环时，直接把指定的输出目录传给 [回放与校验](simulation.md)。
