# 编写受控工具

工具插件只依赖 SDK。只读工具返回 JSON 证据。动作工具返回一次声明式请求，宿主先检查能力、参数和观测时效，再委托原生执行器计量。

```python
class CameraInventory:
    def describe(self):
        return {"name": "camera_inventory", "version": 1,
                "description": "List public camera names", "effect": "read",
                "parameters": {"type": "object", "additionalProperties": False}}
    def execute(self, context, arguments):
        return {"cameras": sorted(context.observation.get("cameras", {}))}

class OpenGripper:
    def describe(self):
        return {"name": "open_gripper", "version": 1, "description": "Open in simulation",
                "effect": "action", "requires": ["gripper_set"], "units": ["m"], "frame": "gripper",
                "parameters": {"type": "object", "additionalProperties": False,
                               "properties": {"arm": {"enum": ["left", "right"]}}, "required": ["arm"]}}
    def execute(self, context, arguments):
        return context.action("gripper_set", arm=arguments["arm"], width_m=0.045)
```

```toml
[project.entry-points."rigo.tool.v1"]
camera_inventory = "my_package:CameraInventory"
open_gripper = "my_package:OpenGripper"
```

安装后设置 `RIGO_TRUSTED_TOOLS_V1=camera_inventory,open_gripper`，或显式调用 `rigo.registry.register_tool("camera_inventory", CameraInventory)`。将名称写进 `agent.toolset`。选择 `open_gripper` 只授予固定操作，直接调用 `gripper_set` 需要另选它。

参数和可选的只读证据返回值使用 JSON Schema。每次调用提交当前观测 ID。重复的请求 ID 与相同负载复用原回执，改变负载或未知执行状态会被拒绝。一个读操作消耗一次调用和零控制步。动作由宿主按实际执行计费。服务、策略权重和环境配置在本机固定。新插件只可组合已有原语。学习型工具另需声明 `effect="learned"` 及环境约束。正式模式只接受有合规逐步接口的工具。
