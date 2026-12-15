# 安装离线宿主

选择可信发行包，核对 `compatibility.json` 中的操作系统、架构和 CPython 次版本。宿主包含本地 PyBullet 示例与客户端接口。权重和硬件驱动需另行准备。

## 验证与安装

从全新解压目录操作。通过独立可信渠道取得 `SHA256SUMS` 的 SHA-256，再使用可信的校验器。校验器会进行临时安装和仿真检查。以下命令另外建立可持续使用的独立环境。

```bash
python verify_release.py . --sha256 "$TRUSTED_SUMS_SHA256"
python -m venv ../rigo-venv
. ../rigo-venv/bin/activate
python -m pip install --no-index --find-links ./wheelhouse 'alpha-agent-sdk[host]==1.2.0'
python -m pip check
```

保持发行目录不变，将结果、本机配置和虚拟环境放在目录外。离线解析依赖失败时，先比对解释器版本和 wheel 平台标签，再选择匹配的发行包。

## 发现已安装组件

```python
from alpha_agent_sdk import Rigo

registry = Rigo().registry
print(registry.harnesses())
print([tool.name for tool in registry.tools()])
```

这里列出所有已注册定义。某次 Episode 实际可用的工具以当次观测为准。隔离插件镜像自带 SDK 子集，请勿给提交的插件 wheel 添加 host 依赖。

[运行首个 Episode](first-episode.md)
