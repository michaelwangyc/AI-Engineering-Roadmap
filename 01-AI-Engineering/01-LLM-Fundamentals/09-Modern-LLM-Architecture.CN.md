# 第 09 课 — 现代大语言模型架构（Modern LLM Architecture）

[English](09-Modern-LLM-Architecture.md) | [简体中文](09-Modern-LLM-Architecture.CN.md)

[目录](README.CN.md) · [← 08](08-Positional-Encoding-RoPE.CN.md) · [10 →](10-LM-Head-Softmax.CN.md)

## 原理

仅解码器（decoder-only）模型对提示和续写使用因果自注意力。编码器（encoder）可以双向注意；编码器—解码器（encoder-decoder）另有从解码器到源序列表示的交叉注意力（cross-attention）。Llama 风格解码器组合前置 RMSNorm、RoPE、GQA 和门控 FFN。混合专家（mixture of experts，MoE）用可学习路由器分数为每个 token 选择少数 FFN。即使名义活跃 FLOPs 较低，路由仍可能造成负载不均和跨设备通信。

## 数学与手算

对于专家输出 E_i(x)，常见的 top-k 路由变体对所选专家归一化权重，再求 w_i E_i(x) 之和。若有八个等规模专家、k=2，每个 token 只使用两个专家的 FFN 计算，但系统须能访问八份权重。总参数和活跃参数还要计入共享层。应用层若小模型每次成本为 1、20% 请求会再试成本为 5 的模型，则期望成本为 1+0.2×5=2 单位，另计路由开销。

## 工程实践

根据留出任务成功率、p95 延迟、上下文表现、结构化输出可靠性和每成功请求成本选择检查点。推理型检查点（reasoning-oriented checkpoint）可能多耗推理 token；使用可外部验证的答案比较不同推理预算，并记录截断。量化（quantization）以可能的质量损失和硬件兼容性限制换取存储或带宽节省；权重及 KV 可分别选精度。追踪 TinyLM 的稠密路径，再与 Mixtral 的路由和专家分发比较。

阅读共享实现中的 `TinyLM`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## 在服务预算内比较模型

以 100 个留出请求为假设案例。基线成本 100 单位、成功 80 个，每成功一次成本为 1.25 单位。推理配置成本 180 单位、成功 90 个，每成功一次成本为 2 单位。若最低要求是成功 88 个，本例只有第二种满足质量要求，它还需满足延迟要求。报告逐任务配对结果、预算耗尽率和置信区间。总体均值可能掩盖数学任务的提升和信息抽取任务的退化。若接口提供推理预算，它属于服务层控制；架构容量由检查点确定。

阅读源码时，对照 Llama 的注意力投影和缓存更新，以及它的解码器 MLP。Mixtral 的稀疏模块计算路由概率、选择专家，再将加权专家输出累加回各 token 行。性能除算术外，还受 token 分发和设备互连影响。

## 面试题

1. 在较小的稠密模型与较大的推理模型或 MoE 模型之间如何选？什么会使比较失效？

[参考答案](Interview-Answers.CN.md#lesson-09)

## 一手参考资料

- [Llama 3 report](https://arxiv.org/abs/2407.21783)
- [T5](https://arxiv.org/abs/1910.10683)
- [Mixtral](https://arxiv.org/abs/2401.04088)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [QLoRA](https://arxiv.org/abs/2305.14314)
