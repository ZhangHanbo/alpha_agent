<section class="hero">
<img src="assets/arm.svg" alt="夹爪悬在方块上方，工具中心点与目标位置分别测量。">
<span class="eyebrow">ALPHA AGENT · SDK 1.2.0</span>
<h1>搭建具身智能体<br>逐步验证决策</h1>
<p>从本地仿真开始。每次替换一个组件，用同一任务的观测、工具回执与原生评分比较结果。</p>
<a class="tile" href="install.html">开始使用 <span>→</span></a>
</section>

## 探索系统

<div class="cards">
<a class="tile" href="architecture.html"><b>架构探索器</b><span>从模型输入到环境回执，逐个查看组件的接口与职责。</span></a>
<a class="tile" href="configure.html"><b>智能体配置器</b><span>组合 Harness、基模、工具和环境，导出 JSON 草案。</span></a>
<a class="tile" href="tools.html"><b>工具目录</b><span>按能力查找参数、单位、提供方和后置条件。</span></a>
<a class="tile" href="episode.html"><b>实验探索器</b><span>查看试次、程序改写、恢复证据和私有经验。</span></a>
<a class="tile" href="policy.html"><b>策略探索器</b><span>调整预测长度和允许执行的动作前缀。</span></a>
<a class="tile" href="reference/index.html"><b>Python SDK</b><span>查找接口签名、类型、异常和协议。</span></a>
</div>

## 首次本地检查

在解压后的发行包中[安装 host 依赖](install.md)，然后使用全新的输出目录。

```bash
python examples/quickstart/smoke.py --output ../runs/first
```

阅读[首个 Episode](first-episode.md)了解如何判断结果。这条离线示例不需要 API 凭据、模型权重或机器人。本站全部交互在浏览器本地运行。另行执行文档中的命令时，请分别核对所需环境。
