# Mac 与 Linux 服务

分别标识控制端、仿真 Worker 与模型服务。安装离线 wheel 集合前核对发行平台。

## Mac 控制端

安装匹配的宿主包，配置本机路径，在回环地址打开 Console。接入外部服务前先跑本地 PyBullet 示例。权重留在指定推理主机。

## Linux 推理主机

单独准备指定版本模型。记录检查点摘要、预处理、推理引擎、数据类型、可用显存和控制频率。兼容 Chat Completions 的服务可以使用 GPU 或 CPU。传输标签无法单独证明实际引擎。比较延迟时要保持条件一致。

Rigo 模型服务使用 `model_servers` 与 `model_profiles`，并绑定预期模型指纹。Chat Completions 端点使用 `api_models`。HIVE 需要独立固定的二进制策略握手。服务保持回环监听，通过已认证的私有隧道访问。

## 隔离插件 Worker

使用已审阅的 Linux Docker 镜像和指定的 gVisor 运行时。检查镜像身份、资源上限和退出清理。SSH 标准输入输出专用于协议。控制端发送 wheel 和获准的输入。端点凭据留在控制端。
