# 兼容与迁移

## 选择入口

| 旧输入 | 保留的行为 | 新实验的做法 |
|---|---|---|
| Harness v1 配置和旧 Session Dispatcher | 原指令与绑定 | 先确认有相同算法的 V3 实现 |
| v2 分段 Episode | 独立准备、修订、历史统计 | 需要连续 Trial 时另建一次实验 |
| Native v3 的 tools Profile | 按旧 Profile 和实际 Worker 展开 | 用迁移命令生成有序名称 |
| Studio v3 的 tools | 仍为服务端点 | 保留服务配置，实验层显式选择工具 |
| 以往结果和资格验证数据 | 原读取器、原口径 | 在新目录执行，分别注明协议版本 |
| 已有隔离插件 | 原授权、摘要和子进程协议 | 按公开端口执行。进程内入口单独授权 |

保留历史版本标识和发行清单。SDK 1.2 的历史 `host` 依赖 Gym 0.6.0。本轮本地配对使用同源码批次的 `alpha-agent-sdk[evaluation]`、Alpha Agent 0.1.0、AlphaGym 1.0.0、CAP 0.1.0 和 Python 3.11。包版本号并不能单独证明所用代码。请验证 wheel 散列，避免把同版本的旧 wheel 混入当前环境。HIVE 客户端和重型仿真环境按需单独安装。

## 转换一个旧 Native 实验

确保旧 Profile、方法、模型和任务可在本机解析。配套示例目录中使用 configs/legacy.json。

```bash
rigo config migrate configs/legacy.json --output migrated.yaml
rigo config diff configs/legacy.json migrated.yaml
rigo eval --config migrated.yaml --preflight
```

迁移命令只创建新文件。它按当前环境解析旧 Profile，核对名称映射、任务、冻结产物、经验、预算和初态，随后对新配置预检。示例的 motion 在这套双臂部署下展开为 `[focus_view, ee_move, gripper_set]`。不同 Worker 的可用工具可能不同。不要手抄这个列表去替换其他后端。

`diff` 对两个可解析的研究配置比较实际计划和预检后的组件身份。无差异时输出空对象、返回 0，有差异时输出 before 和 after 并返回非零。它不能证明某个未保留历史权重的远程模型与过去一致。

遇到以下条件时，请保留原配置，并在新实验中明确决定语义。

- 旧输入为多任务、v1、v2 或含自定义原始案例。分别建立新实验，核对两侧的测试 ID 和实际初态。
- Studio 服务列表、非恒等工具别名或动作包装。先在宿主部署服务，并为包装动作实现独立工具。把希望公开的名称依次列入 `agent.toolset`。
- 历史请求 ID、显式经验库摘要或无法等价映射的能力。保留原试验目录和旧读取器。新执行使用新目录。
- 缺少模型、工具、策略身份或运行时。修复本地部署后重新预检。不要通过自动补工具或默认模型绕过失败。

## 回退

新旧入口由根字段 `contract` 分流。需要复现旧实验时，使用原工作树、历史配对 wheel、原本机配置和原计划。旧版宿主无法解释新插件时，撤回新插件授权并回到老版本输入，避免将 `agent.toolset` 机械改名为 `tools`。切换协议前后的成功率需分开报告。
