# 编写独立 Harness

依赖公开的 `alpha_agent_sdk`。声明任务兼容性、模型能力和必要工具。一个不使用模型的回合可以只读取相机清单。

```python
from alpha_agent_sdk import HarnessSpecV3

class Inspect:
    def describe(self):
        return HarnessSpecV3("inspect_view", "1.0", experience_format="none",
                             required_tools=("camera_inventory",))

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        obs = trial.observe()["observation"]
        reply = trial.call("camera_inventory", {}, observation_id=obs["id"],
                           request_id="first-camera-list")
        trial.finish()
        return {"cameras": reply["receipt"]["evidence"]["cameras"]}
```

通过 `rigo.registry.register_harness("inspect_view", Inspect)` 注册到一个实例。独立安装时在插件的 pyproject.toml 中加入如下声明，安装后将 `inspect_view` 加入 `RIGO_TRUSTED_HARNESSES_V3`。

```toml
[project.entry-points."rigo.harness.v3"]
inspect_view = "my_package:Inspect"
```

方法描述中的 `experience_format` 指定经验编码，如 `aspire-markdown`。可选的 `layout_protocol` 指定布局分区约束。二者独立，读取 Markdown 技能不会隐式启用 ASPIRE 的种子分区。访问权限由库的读者和环境名单决定。`required_tools` 中的名称必须出现在实际授权的工具集中。

CAP 包中的 `aspire-native`、`sym-ex-native` 和 `rax-live` 使用同一注册方式。按需设置 `RIGO_TRUSTED_HARNESSES_V3`，同名覆盖、未安装的授权项和声明不匹配都会报错。可用 [minimal_harness](../rigo-harness-v3.md#local-cap-simulation) 验证独立安装和本地执行。

宿主在每轮创建新实例。返回值用于算法审计。最终判分只从环境读取。需要模型的算法声明 `requires_model=True`，使用图像或函数调用时分别声明 `requires_images`、`requires_tool_calls`。需要执行 Python 程序的方法声明 `requires_program`。在无法约束任意 Python 的 Studio 本地 Worker 上，使用受控动作或工具序列。

V3 的 `debug_task` 可通过授权的 TaskPort 申请调试回合，`prepare` 可用于显式开发。需要正式评测时声明 `supports_step=True`，并实现 `step_policy(model, tools)`，返回接收公开传感器、空信息对象和原生动作规格的可调用对象。见 [正式评测](../evaluation/benchmark.md)。
