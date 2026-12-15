# 第二轮重构与验收记录

记录时间为 2026 年 12 月 15 日，新加坡。范围以本地工作树为准。既有修改、研究资产、旧发布清单和资格验证产物均保留。四仓的初始 HEAD 分别是 alpha_agent `e798ab6`、agentic-on-liberopro `5e7c3af`、alpha_gym `a8aba29` 和 alpha_policy `51eff79`。这些提交本身不包含本轮未提交的源码。

## 研究者会看到什么

三类独立入口是 `rigo.harness.v3`、`rigo.model.v1`、`rigo.tool.v1`。三个外部包只导入公开 SDK。安装并在宿主授权后，实际增加 Harness、模型、只读工具、复用原语的动作工具，各自所需的宿主源码修改数都是 0。常规替换仅修改一个实验文件。一个独立包的最小示例包含一个 Python 模块和一份 pyproject.toml。新底层驱动不在此接口内。

同一份 `dual_franka/block_transfer` 配置实际经过 SDK、CLI 和 Studio HTTP，在相同原生 Worker 上三次执行。配置摘要、首次重置、工具顺序和原生结果一致，每次消耗 10 个控制步。三个实验分别保留 ID 与摘要。两个不同环境的矩阵则被比较器识别为不可直接配对。

## 删除、合并与保留清单

| 范围 | 实际处理 | 理由与验证 |
|---|---|---|
| Rigo 方法目录 | 将 V2/V3 对方法能力的重复判断移入 evaluation/adapters.py 的 MethodInfo 和共享构造逻辑。V3 registry 复用授权发现 | 共同描述名称和能力，保留不同调试、分段及回合语义 |
| SDK 注册 | ComponentRegistry 持有实例级 HarnessRegistry 与模型、工具工厂。删除单独创建的平行 V3 注册对象 | SDK 预检和执行读取同一实例。冲突与实例隔离测试 |
| 配置 | CLI 与 SDK 共享 core/jsonio.read_config 和 interfaces/sdk/portable.parse。拒绝 JSON/YAML 重复键 | 消除解析顺序对权限的影响，保留老输入版本分流 |
| 工具 | 公开 ToolContext、ToolAction 和 ToolPlugin。selection.SelectedTools 在每次 Trial 从工厂创建实例，解析有序授权、参数和原语 | 旧 REGISTRY 仍描述内置底层驱动。常规插件无需写入它。禁用、陈旧观察、越权、重复请求和不可复制资源有回归测试 |
| 动作执行 | 一次解析得到请求和回执。会话内复用解析后定义，按能力组处理学习型动作。HIVE 调用拆为边界检查、动作检查及前缀执行 | 原语保留实际计量和唯一控制权。LIBERO 的部署适配仍知道 vla_act |
| 模型与计费 | SDK 适配已有 ChatResult，StudioModel 提供相同的 ModelCompletion。统一身份和可见工具校验 | 旧传输、供应商差异留在适配层。费用缺失不填 0 |
| Studio | 增加共享 SDK 的 portable API 和动态实验页，抽取 V2/V3 resources。模型按需加载。GraspNet 删除重复数组编码并复用 providers/wire.py | 老版服务地址和旧页面继续可用。无法约束的 CAP Python 路径在本地 Worker 拒绝 |
| AlphaGym | Case 迁移、目录和单例或全量展开共用 core/cases。录像读取共用 recording/journal。外层 evaluation/cohorts 重建协议证据 | 执行、判分和资格文件保持原样。连续配对、历史读取和篡改测试 |
| HIVE | hive/wire.py 集中客户端元数据和流身份。Rigo 的 SDK 与 provider 复用 hive_wire 校验。Franka 使用 HIVE 的专用协议 | 保持独立训练，避免 HIVE 反向依赖宿主。两种动作空间各有适配器 |
| 诊断结果 | 保留 HIVE 的所有尝试与分组，Rigo 从逐次记录重算覆盖和分母 | 防止按最后一次尝试覆盖失败。统一评测不把训练诊断投影成正式成绩 |
| 兼容与测试 | 保留 V1、旧 Session、分段 Episode、隔离 wheel 和历史基准。共享 Studio 客户端的测试 transport，修复相对解释器路径识别 | 保留不同职责。按仓库已有风格门禁整理相关历史格式，纯格式文件对照 Python AST |

## 本机验证结果

各行有交集，不应相加。

| 验收 | 本次结果 |
|---|---|
| 上轮基线 | 变更前 162 项通过。相同选题命令增加 Gym 等回归后为 178 项，全部通过 |
| Rigo | 673 项通过，按标记排除 110 项。Pyright 0 错误，5 条依赖约束通过，跨包私有导入和包环均为 0 |
| 四仓强制集成 | SDK、原生协议和 HIVE 66 项，Studio 21 项，全部通过，遇到跳过即失败 |
| Gym | 定向回归 161 项通过，mypy 检查 12 个源文件。核对 27 个冻结源和参考引擎。五类协议完成七组目录核验 |
| Studio | Python 常规 171 项，另 7 项需显式启用。原生模拟器套件 90 项。Chromium、WebKit 各 57 项。OpenAPI 一致性、TypeScript 与前端构建通过 |
| HIVE | 策略仓 81 项和单独 1 项原生步进通过。真实 Classic 仿真与本地合成策略两次握手路径分别执行 5+2 步，无模型组调用 LLM 0 次，Agentic 组 2 次 |
| 独立安装 | 7 个本地 wheel 通过依赖校验，无源码目录的 Native 8/8。Studio HTTP 固定测试 Worker 8/8。两组任务成功均为 0/8 |
| 正式逐步接口 | 通过公开 SDK 调用 Franka dev 原生 evaluator，在首次控制后的下一次决策主动取消。计划 120、尝试 1、完成 0、无正式分数 |
| 独立正向对照 | Gym 自带特权脚本在 seed 0 下连续复测，1,223 步原生成功、奖励 1。该结果只说明仿真和判分可工作 |

## 保留限制

- 独立 Python 入口只适用于获授权的代码。工具上下文限制可用协议，不能把同进程 Python 当作恶意代码沙箱。保留原隔离插件路径。运行中无法抢占任意阻塞的第三方函数。
- 跨仓工作流使用手动触发和固定 SHA。已在本机执行对应的严格脚本，未向远端推送或触发 CI。旧发布流水线和 PyPI 元数据未升级到本批工作树。
- 3 项完整 OpenPI 测试在缺少训练依赖时跳过。macOS 缺少 Linux CPU 亲和性和 /proc 等机制，13 项并行隔离测试未通过。cuRobo 缺 franka_panda.urdf，相关单项未通过。没有通过放宽约束规避这些失败。
- CLI 迁移限可等价还原的单任务 Native V3。正式入口只允许提供 step_policy 的方法及兼容工具。协议全量成绩、实体硬件、付费推理与真实权重效果未验证。
- 现有风格检查按仓库历史基线通过。结构统计仍有 2 个超过 100 行的函数，77 个复杂度超过 10 的函数，L0–L3 完整注解覆盖为 105/506。后续需按业务边界继续简化，不能据此宣称达到全部结构目标。

复现方式见[实验配置](experiment-config.md)、[协议说明](evaluation/protocols.md)和[迁移](migration.md)。在具备对应依赖的环境中执行 `bash scripts/check_portable.sh`。设置 `CAP_STUDIO_ROOT` 指向 Studio 检出目录即可同时执行 HTTP 集成组。配套工作区的 evidence 目录包含独立安装快照、每次尝试和完整检查记录。
