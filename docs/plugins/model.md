# 接入模型

商业模型和本地 OpenAI 兼容服务共用 ChatProfile。下列为本机 JSON 模板。先把示例地址、部署名称和能力改成实际值。商业服务只引用密钥环境变量名。

```json
{
  "api_models": {
    "commercial_vl": {
      "transport": "commercial_api",
      "base_url": "https://api.example.com/v1",
      "key_env": "ALPHA_MODEL_KEY",
      "model": "your-model-id",
      "images": true,
      "tool_calls": true
    },
    "local_vllm": {
      "transport": "vllm",
      "base_url": "http://127.0.0.1:8000/v1",
      "model": "your-local-deployment",
      "images": true,
      "tool_calls": true
    }
  }
}
```

配置 `agent.model: local_vllm` 即可切换。不要将密钥、带凭据的 URL 或模型客户端对象放进实验文件。显式 `preflight(config, probe=True)` 允许一次能力探测，这可能产生费用。普通预检只检查本机配置和已声明能力。

自定义模型实现三项操作。

1. `identity` 返回可序列化的稳定标识，包括模型名、修订、图像及工具支持。更换权重时更新修订。
2. `preflight()` 返回 `ModelReadiness(ready=True, identity=..., reason=None)`。调用失败时提供可公开的错误原因。
3. `complete(messages, *, tools=None, tool_choice=None)` 返回 `ModelCompletion`，包含相同身份、模型名称、文本、结构化调用、用量、延迟和实际成本。无法支持的调用约束应报错。未知费用使用 null。

可直接执行 `rigo.registry.register_model("my_model", MyModel)`。独立安装时使用以下声明，并在宿主本机设置 `RIGO_TRUSTED_MODELS_V1=my_model`。

```toml
[project.entry-points."rigo.model.v1"]
my_model = "my_package:MyModel"
```

工厂应是无参构造器，保持构造无网络副作用。推荐每轮使用新实例。历史已注册对象仍按对象原有生命周期工作。
