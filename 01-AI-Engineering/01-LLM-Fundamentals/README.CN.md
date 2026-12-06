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

## 教材修订进度

第 01、02 课已按 [V2.1 课程标准](../../CURRICULUM_STANDARD.md)修订双语课文。审计对照了第 03–14 课的中英文版本。共同缺口是概览、动机、可验收学习目标、带衔接的提纲、总结和独立自测。下表补充每课已有的教学材料与具体待补内容。第 13、14 课分别保留实验课和模拟面试的专项形式。

| 课次 | 已有材料与待补内容 |
| --- | --- |
| [03](03-Embedding.CN.md) | 已有查表与重复 ID 梯度例。需从 one-hot 表达式推导 scatter-add，用一个批次串起查表、权重共享和验证。 |
| [04](04-Neural-Networks.CN.md) | 已有标量 ReLU 例。需用一个可运行案例推导批量形状、各参数梯度和有限差分检查。 |
| [05](05-Self-Attention.CN.md) | 已有因果注意力图与手算输出。需展开方差推导，并用同一输入串起投影、掩码矩阵、逐行 softmax、加权求和与一致性测试。 |
| [06](06-Multi-Head-Attention.CN.md) | 已有形状与参数量。需逐步演算拆头、分组、拼接与输出投影，从矩阵推导参数和缓存节省量。 |
| [07](07-Transformer-Block.CN.md) | 已有 RMSNorm 与残差雅可比示例。需手算一个小模块的两条残差分支及 SwiGLU，验证中间结果并解释前置和后置归一化差异。 |
| [08](08-Positional-Encoding-RoPE.CN.md) | 已有相对旋转恒等式。需从二维旋转展开推导，并演示缓存解码中错误偏移和修正后的分数。 |
| [09](09-Modern-LLM-Architecture.CN.md) | 已有服务预算案例。需演算 token 级 MoE 路由与加权汇总，再把计算和内存成本接到服务决策上。 |
| [10](10-LM-Head-Softmax.CN.md) | 已有稳定 softmax 和 top-p 例。需逐步推导损失梯度，在同一行 logits 上比较温度、top-k 和 top-p，给出预期结果。 |
| [11](11-Training-Alignment.CN.md) | 已有 DPO margin 导数和 LoRA 参数量。需用同一提示和偏好对走完掩码、序列评分与损失，讲清 SFT、RLHF、DPO、GRPO 和 LoRA 的使用条件。 |
| [12](12-Inference-KV-Cache.CN.md) | 已有缓存容量和流式时间例。需跟踪预填充及两步解码的形状和偏移，并关联一致性测试与延迟测量。 |
| [13](13-Implementation-Experiments.CN.md) | 已有可运行实验与历史测量。需加入带假设、控制变量、一致性判据和结果解读答案的引导实验。 |
| [14](14-Technical-Interview.CN.md) | 已有计时模拟和评分准则。需补完整排障示范、同难度新题、明确验收条件和按能力划分的补弱路径。 |
