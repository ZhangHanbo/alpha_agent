# 配置与错误

将可移植实验与本机路径、凭据分开存放。使用 `RunConfig.to_dict()` 输出 CLI 表示。对照<a href="../data/schemas/RigoConfig.json">运行配置规范</a>或<a href="../data/schemas/PluginManifest.json">插件清单规范</a>检查字段。

## 配置查找顺序

CLI 优先读取子命令前的 `--local PATH`，然后依次查找 `RIGO_LOCAL_CONFIG`、当前目录的 `rigo.local.json` 和用户配置目录。自动化建议显式指定文件。`--plugin` 会替换预设中的整段策略，包括其设置。需要保留设置时直接使用预设。

## 常见故障

| 信号 | 处理 |
| --- | --- |
| `MissingDependencyError` | 检查 host 依赖、Python 版本和可选 Worker 安装 |
| `ContractError` | 核对字段类型、身份、坐标系和观测时效 |
| `PolicyError` | 核对技能流归属及关闭确认 |
| `FileExistsError` | 保留已有证据并选择新路径 |
| 工具不可用 | 核对当次 Episode 的工具规范、能力与提供方绑定 |

可用参数见<a href="reference/cli.html">自动生成的命令清单</a>。共享配置中不要写入密钥值。
