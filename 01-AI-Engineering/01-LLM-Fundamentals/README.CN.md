# 大语言模型基础（LLM Fundamentals）

[English](README.md) | [简体中文](README.CN.md)

[仓库首页](../../README.md) · [30 天路线](../../ROADMAP.md) · [课程标准](../../CURRICULUM_STANDARD.md)

本章从 token 概率出发，逐步实现并调试因果语言模型（causal language model）。建议具备基础代数和 Python 知识。

1. 入门闭卷检查。给定前缀，因果语言模型输出什么？如何为概率分别为 0.5 和 0.2 的两个连续 token 计分？训练和续写有何区别？
2. 根据结果规划学习。能解释的主题先独立做练习，遇到陌生机制时阅读整节。
3. 先读原理并手算，再实现、测试和记录实验配置及实测结果。
4. 用英文解释机制，从空白推导关键公式并演示实现。换样例复测薄弱点。

## 课程顺序

| 课次 | 主题 | 译文 |
| --- | --- | --- |
| 01 | [语言建模与大语言模型基础](01-Language-Modeling.CN.md) | [English](01-Language-Modeling.md) |
| 02 | [分词机制](02-Tokenization.CN.md) | [English](02-Tokenization.md) |
| 03 | [嵌入向量](03-Embedding.CN.md) | [English](03-Embedding.md) |
| 04 | [神经网络与前向传播](04-Neural-Networks.CN.md) | [English](04-Neural-Networks.md) |
| 05 | [自注意力与 QKV](05-Self-Attention.CN.md) | [English](05-Self-Attention.md) |
| 06 | [多头注意力](06-Multi-Head-Attention.CN.md) | [English](06-Multi-Head-Attention.md) |
| 07 | [Transformer 模块](07-Transformer-Block.CN.md) | [English](07-Transformer-Block.md) |
| 08 | [位置编码与 RoPE](08-Positional-Encoding-RoPE.CN.md) | [English](08-Positional-Encoding-RoPE.md) |
| 09 | [现代大语言模型架构](09-Modern-LLM-Architecture.CN.md) | [English](09-Modern-LLM-Architecture.md) |
| 10 | [语言模型输出层与 Softmax](10-LM-Head-Softmax.CN.md) | [English](10-LM-Head-Softmax.md) |
| 11 | [大语言模型训练与对齐](11-Training-Alignment.CN.md) | [English](11-Training-Alignment.md) |
| 12 | [大语言模型推理与 KV 缓存](12-Inference-KV-Cache.CN.md) | [English](12-Inference-KV-Cache.md) |
| 13 | [实现与实验](13-Implementation-Experiments.CN.md) | [English](13-Implementation-Experiments.md) |
| 14 | [大语言模型技术面试](14-Technical-Interview.CN.md) | [English](14-Technical-Interview.md) |

## 结章验收

先运行[共享实验并查看实测结果](13-Implementation-Experiments.CN.md)，再完成[限时面试](14-Technical-Interview.CN.md)，最后核对[参考答案](Interview-Answers.CN.md)。独立推导带掩码注意力及张量形状，完成实现与测试，解释可复现的缓存实验，并在延迟和成本预算内选择模型。个人评估记录单独保存。

## 教材修订状态（Textbook Revision Status）

第 01–14 课的中英文教材均已进行教材式扩写。第 02–13 课的核心独立公式使用 GitHub math 代码块；两种语言共享公式、代码和参考实验。第 13 课是 Mini GPT 引导实践，第 14 课提供 45 道英文主问题、45 道进阶追问、4 个综合案例及独立双语参考答案。

| 范围 | 内容 |
| --- | --- |
| 01–04 | 语言建模、分词、嵌入、神经网络的基础与数学 |
| 05–08 | Attention、MHA/GQA、Decoder Block、RoPE 的完整推导和算例 |
| 09–12 | 现代架构、输出概率与采样、训练对齐、推理与 KV Cache |
| 13 | [Mini GPT 综合实践](13-Implementation-Experiments.CN.md)：实现、训练、生成、正确性/质量/性能实验 |
| 14 | [闭卷英文面试与答辩](14-Technical-Interview.CN.md)及[独立答案](Interview-Answers.CN.md) |

教材修订完成不等于学习验收完成，也不等于所有新实验已经运行。第 13 课明确区分历史测量与待运行的新增练习。发布前仍应核对网页实际公式渲染；根据学习反馈持续修订。个人诊断记录不公开。
