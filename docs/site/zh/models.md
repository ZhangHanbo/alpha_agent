# 接入基模

把 `model.profile` 写入可移植运行配置，通过本机的 `api_models` 解析。CaP 默认使用文本生成 Python 策略。如需图像输入，请启用视觉并选择支持图像的模型。

| 传输方式 | 准备工作 |
| --- | --- |
| `codex_cli` | 安装 CLI 并完成登录，指定模型及 CLI 版本。适配器通过独立只读进程推理。 |
| `vllm` | 启动兼容 Chat Completions 的端点，填写地址和实际提供的模型 ID，另记实际推理引擎。 |
| `commercial_api` | 核对供应商的视觉和函数调用格式，用环境变量提供凭据。 |

## 配置宿主模型

替换示例地址、模型和版本。不要把密钥值写入实验配置或插件设置。部分供应商要求把 `token_parameter` 设为 `max_completion_tokens`。

```json
{
  "api_models": {
    "commercial-vlm": {
      "transport": "commercial_api",
      "base_url": "https://provider.example.invalid/v1",
      "model": "your-vision-model",
      "revision": "your-pinned-revision",
      "key_env": "RIGO_MODEL_KEY",
      "images": true,
      "tool_calls": true,
      "timeout_s": 120
    }
  }
}
```

## 运行前探测

以下代码会发送推理请求，可能产生费用。请先确认哪些观测允许离开本机。预检会测试能力，开启视觉时包括合成图片。通过预检后仍需评估实际工具选择质量。

```python
from alpha_agent_sdk import Rigo

client = Rigo(local="../rigo.local.json")
config = "examples/quickstart/franka.json"
ready = client.doctor(config, probe_models=True)
if ready.ready:
    result = client.run(config, output="../runs/agent")
    print(result.to_dict())
```

模型插件转换宿主返回的文本。HIVE 策略预测动作序列。两者都无需直接读取基模凭据。

## 在 Python 中绑定受信模型

使用 `client.registry.register_model(name, model)` 绑定可信的 `ModelPort`。在同一客户端的 `ModelConfig.profile` 中选择这个名称。提供稳定的身份，实现预检与推理接口。注册不会改写本机配置。

三种传输方式的配置见 `examples/models/profiles.example.json`。可用 `python examples/models/describe.py` 列出配置名，不发送推理请求。
