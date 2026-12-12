# 第 14 课 — 大语言模型技术面试（LLM Technical Interview）

[English](14-Technical-Interview.md) | [简体中文](14-Technical-Interview.CN.md)

[目录](README.CN.md) · [← 13](13-Implementation-Experiments.CN.md)

## 概览（Overview）

本课是闭卷英文技术面试与项目答辩练习，覆盖前十三课。这些是原创练习题，不是大厂内部真题。

## 为什么要学（Motivation）

顶尖 Entry-level AI Engineer 需要独立解释机制、手算维度、实现不变量、分析陌生故障，而非背定义。

## 学习目标与课程提纲（Learning Objectives & Outline）

按领域进行原理、数学、实现与权衡训练；完成综合案例；用证据评分，定位薄弱点并延迟复测。

## 使用方法

先英文回答主问题，再打开追问，最后查看独立答案。先说假设、推导、工程意义及验证方法。限时模拟：模型路径10分钟，Attention 实现15分钟，缓存排错10分钟，模型选择10分钟，项目答辩15分钟。

## 专项题库

### 1. 语言建模 (Language modeling)

**Q01. Derive the probability of a three-token continuation with conditionals .5, .2, .1. Explain why logs are used.**

三个条件概率为 .5、.2、.1，推导续写概率，解释为什么用对数。

<details>
<summary>进阶追问（Follow-up）</summary>

What does this probability say about factual accuracy?

这个概率能说明事实准确率吗？

</details>

**Q02. A bigram has counts A→B=3, A→C=1. Compute MLE and add-one probabilities over B,C,D.**

Bigram 的 A→B=3、A→C=1，候选 B,C,D，计算 MLE 和加一平滑。

<details>
<summary>进阶追问（Follow-up）</summary>

Why is increasing n not always beneficial?

为什么增大 n 不一定更好？

</details>

**Q03. For target probabilities .25 and .5, calculate mean NLL and perplexity.**

目标概率 .25 与 .5，求平均 NLL 与困惑度。

<details>
<summary>进阶追问（Follow-up）</summary>

Can perplexity compare different tokenizers directly?

不同分词器的困惑度能直接比较吗？

</details>

### 2. 分词 (Tokenization)

**Q04. Compare word, character, byte and subword tokenization.**

比较单词、字符、字节、子词分词。

<details>
<summary>进阶追问（Follow-up）</summary>

How does vocabulary size affect model parameters?

词表大小如何影响模型参数？

</details>

**Q05. Train two byte-BPE merges on two copies of abab, then encode ababab. Base IDs 97 and 98; new IDs start at 256.**

两份 abab 训练两轮 BPE，再编码 ababab。基础 ID 97、98，新 ID 从 256 开始。

<details>
<summary>进阶追问（Follow-up）</summary>

How are overlaps and ties handled?

怎样处理重叠和平局？

</details>

**Q06. The tokenizer is replaced with one of identical vocabulary size and model quality collapses. Diagnose.**

替换同词表大小的 Tokenizer 后质量崩溃，如何排查？

<details>
<summary>进阶追问（Follow-up）</summary>

Why is round-trip encoding insufficient?

为何往返编码成功仍不足？

</details>

### 3. 嵌入 (Embeddings)

**Q07. V=50,000, d=768, B=4, T=10. Derive table, output shape and FP16 memory.**

V=50,000、d=768、B=4、T=10，求表、输出形状及 FP16 内存。

<details>
<summary>进阶追问（Follow-up）</summary>

What does weight tying save?

Weight Tying 节省什么？

</details>

**Q08. Explain lookup as one-hot matrix multiplication and derive repeated-ID gradients.**

解释查表与独热矩阵乘法，推导重复 ID 梯度。

<details>
<summary>进阶追问（Follow-up）</summary>

How does a mean loss reduction affect this?

损失平均归约如何影响结果？

</details>

**Q09. Why are raw token embeddings not necessarily suitable retrieval vectors?**

为什么原始词元嵌入不一定适合检索？

<details>
<summary>进阶追问（Follow-up）</summary>

When do cosine and dot-product rankings agree?

余弦与点积排序何时一致？

</details>

### 4. 神经网络 (Neural networks)

**Q10. Prove two affine layers without activation collapse into one.**

证明无激活的两个仿射层可合并。

<details>
<summary>进阶追问（Follow-up）</summary>

Why can negative ReLU activations have zero gradient?

负 ReLU 激活为何梯度为零？

</details>

**Q11. x=2,w=3,b=1,target=5,L=.5(y-target)^2. Derive output, loss and gradients.**

x=2,w=3,b=1,target=5，平方损失系数 .5，推导输出损失及梯度。

<details>
<summary>进阶追问（Follow-up）</summary>

How can finite differences verify the gradient?

有限差分怎样验证梯度？

</details>

**Q12. Why does a position-wise FFN not mix tokens?**

逐位置 FFN 为什么不混合 token？

<details>
<summary>进阶追问（Follow-up）</summary>

What changes in a gated FFN?

门控 FFN 有何变化？

</details>

### 5. 自注意力 (Self-attention)

**Q13. X:[6,512], query/key width 64, value width 32. Derive Q,K,V, scores and output shapes.**

X:[6,512]，Q/K 宽64、V宽32，推导全部形状。

<details>
<summary>进阶追问（Follow-up）</summary>

How do cross-attention shapes differ?

Cross-Attention 形状有何区别？

</details>

**Q14. Derive the square-root scaling under independent zero-mean unit-variance components.**

在独立零均值单位方差假设下推导平方根缩放。

<details>
<summary>进阶追问（Follow-up）</summary>

What happens if we scale by d_k instead?

直接除 d_k 会怎样？

</details>

**Q15. Q=[1,2], K=[1,2], V=[10,20], head width one. Compute causal output.**

Q=[1,2]、K=[1,2]、V=[10,20]、头宽1，计算因果输出。

<details>
<summary>进阶追问（Follow-up）</summary>

Why use negative infinity rather than zero to mask?

为什么屏蔽用负无穷而非零？

</details>

**Q16. Design a causality and numerical-stability test.**

设计因果性及数值稳定性测试。

<details>
<summary>进阶追问（Follow-up）</summary>

Why can shape-only tests miss a reversed mask?

为什么形状测试不能发现反向掩码？

</details>

### 6. 多头注意力 (Multi-head attention)

**Q17. d=1024, 16 Q heads, 4 KV heads. Derive projection/head shapes and map Q head 13.**

d=1024、16 Q头、4 KV头，推导形状与 Q头13 分组。

<details>
<summary>进阶追问（Follow-up）</summary>

Compute the parameter count.

计算参数量。

</details>

**Q18. Calculate attention weights for the previous configuration, without bias.**

计算上一配置 Attention 参数量，不计偏置。

<details>
<summary>进阶追问（Follow-up）</summary>

Why is compute not reduced by four automatically?

为何计算不自动减少为四分之一？

</details>

**Q19. How do you test a head-merge bug with correct final shape?**

最终形状正确时如何检测 Head 合并错误？

<details>
<summary>进阶追问（Follow-up）</summary>

Why is a one-token test insufficient?

为什么单 token 测试不够？

</details>

### 7. Transformer 模块 (Transformer blocks)

**Q20. Compute LayerNorm and RMSNorm of [2,0] with unit scales, zero shift and negligible epsilon.**

[2,0]、单位缩放零平移忽略 epsilon，计算 LN 和 RMSNorm。

<details>
<summary>进阶追问（Follow-up）</summary>

Which axis is normalized?

归一化哪条轴？

</details>

**Q21. Derive residual Jacobian and compare pre-norm/post-norm.**

推导残差雅可比，比较 Pre-Norm/Post-Norm。

<details>
<summary>进阶追问（Follow-up）</summary>

What happens when both branch outputs are zero?

两分支输出为零时怎样？

</details>

**Q22. Compare standard and SwiGLU FFN parameter counts for d=768,m=2048.**

d=768,m=2048，比较普通与 SwiGLU FFN 参数。

<details>
<summary>进阶追问（Follow-up）</summary>

Why match parameter or compute budgets in a comparison?

比较时为何匹配参数或计算预算？

</details>

### 8. 位置与 RoPE (Positions and RoPE)

**Q23. Explain permutation equivariance of unmasked attention and the effect of a causal mask.**

解释无掩码 Attention 的置换等变及因果掩码影响。

<details>
<summary>进阶追问（Follow-up）</summary>

Does a causal mask explicitly encode distance?

因果掩码显式编码距离吗？

</details>

**Q24. Prove RoPE relative-position identity and qualify its content assumption.**

证明 RoPE 相对位置恒等式，说明内容固定条件。

<details>
<summary>进阶追问（Follow-up）</summary>

Why is V usually not rotated?

为什么通常不旋转 V？

</details>

**Q25. Cached decode resets position IDs to zero. How would you detect and fix it?**

缓存解码位置从零重新开始，如何检测与修复？

<details>
<summary>进阶追问（Follow-up）</summary>

What changes with padding or a sliding window?

Padding 或滑动窗口会改变什么？

</details>

### 9. 现代架构 (Modern architectures)

**Q26. Compare encoder-only, decoder-only and encoder-decoder attention pathways.**

比较三类架构的注意力路径。

<details>
<summary>进阶追问（Follow-up）</summary>

Source length 7 and target length 4: cross-attention score shape?

源7目标4，交叉分数形状？

</details>

**Q27. MoE: 8 experts of 100M weights, 200M shared, top-2. Derive total and active parameters.**

MoE 八专家各一亿，共享两亿，Top-2，求总与活跃参数。

<details>
<summary>进阶追问（Follow-up）</summary>

Why can MoE have poor tail latency?

MoE 尾延迟可能为何较差？

</details>

**Q28. A 4-bit model is slower than FP16. Diagnose.**

4-bit 模型比 FP16 慢，如何排查？

<details>
<summary>进阶追问（Follow-up）</summary>

How would reasoning budget affect model selection?

Reasoning Budget 怎样影响模型选择？

</details>

### 10. 输出与采样 (Output and decoding)

**Q29. Derive cross-entropy gradient with respect to logits.**

推导交叉熵对 logits 梯度。

<details>
<summary>进阶追问（Follow-up）</summary>

Why pass raw logits to CrossEntropyLoss?

为何传原始 logits？

</details>

**Q30. Compute stable softmax for [1000,1000,999] and third-target loss.**

计算 [1000,1000,999] 稳定 Softmax 及第三目标损失。

<details>
<summary>进阶追问（Follow-up）</summary>

What if all candidates are masked?

所有候选被屏蔽怎么办？

</details>

**Q31. Probabilities [.5,.3,.15,.05]: apply top-k=2 and top-p=.9.**

概率 [.5,.3,.15,.05]，计算 Top-k=2 与 Top-p=.9。

<details>
<summary>进阶追问（Follow-up）</summary>

Why does positive temperature preserve rank but change nucleus size?

为何正温度保序却改变 nucleus 大小？

</details>

**Q32. Explain why syntactically valid JSON can still be an unauthorized tool call.**

为什么语法合法 JSON 仍可能是越权工具调用？

<details>
<summary>进阶追问（Follow-up）</summary>

What if a token contains several syntax characters?

一个 token 含多个语法字符怎么办？

</details>

### 11. 训练与对齐 (Training and alignment)

**Q33. Distinguish teacher forcing, attention mask and loss mask.**

区分教师强制、Attention Mask 与 Loss Mask。

<details>
<summary>进阶追问（Follow-up）</summary>

How does an unshifted label cause leakage?

未移位标签如何泄漏？

</details>

**Q34. Two batches have 5 scored tokens with loss sum 8 and 15 with sum 9. Compute combined NLL.**

两批计分5、15个，损失总8、9，求联合 NLL。

<details>
<summary>进阶追问（Follow-up）</summary>

What if no targets are scored?

无计分目标如何处理？

</details>

**Q35. Compare SFT, DPO, reward-model RLHF/PPO and GRPO.**

比较 SFT、DPO、RLHF/PPO、GRPO。

<details>
<summary>进阶追问（Follow-up）</summary>

What can reward hacking look like?

Reward Hacking 会怎样出现？

</details>

**Q36. DPO policy gap 1, reference gap 2, beta=.5. Compute loss and gradient direction.**

DPO 策略差1、参考差2、beta=.5，求损失与梯度方向。

<details>
<summary>进阶追问（Follow-up）</summary>

Why align completion masks consistently?

为何 Completion Mask 要一致？

</details>

**Q37. A 4096×1024 weight, rank16 LoRA. Compute trainable weights and explain QLoRA.**

4096×1024、rank16 LoRA，求训练权重并解释 QLoRA。

<details>
<summary>进阶追问（Follow-up）</summary>

When would RAG be better for changing facts?

变化事实何时更适合 RAG？

</details>

### 12. 推理与服务 (Inference and serving)

**Q38. A four-token prompt generates two tokens. How many cached positions just after second selection?**

四 token Prompt 生成两个，刚选第二个时缓存多少位置？

<details>
<summary>进阶追问（Follow-up）</summary>

What changes with speculative verification?

推测验证如何影响记账？

</details>

**Q39. Compute FP16 KV payload: 24 layers, 4 KV heads, head width128, length8192, batch1.**

FP16、24层、4 KV头、头宽128、长度8192、批1，求缓存载荷。

<details>
<summary>进阶追问（Follow-up）</summary>

How do variable lengths change the formula?

不等长序列怎样改变公式？

</details>

**Q40. Why does cached dense decode still become more expensive with longer context?**

为何有缓存的稠密 Decode 仍随上下文增加成本？

<details>
<summary>进阶追问（Follow-up）</summary>

Why may short CPU benchmarks show no speedup?

为何短 CPU 基准可能无加速？

</details>

**Q41. Differentiate continuous batching, prefix cache, PagedAttention, FlashAttention, speculative decoding.**

区分连续批处理、前缀缓存、PagedAttention、FlashAttention、推测解码。

<details>
<summary>进阶追问（Follow-up）</summary>

Which requires tenant isolation for reused state?

哪些状态复用需租户隔离？

</details>

**Q42. Arrivals 100,125,155,190 ms, completion200, start0. Compute TTFT, ITLs, TPOT and E2E.**

到达100、125、155、190 ms，完成200，开始0，求性能指标。

<details>
<summary>进阶追问（Follow-up）</summary>

How would you distinguish buffering from model latency?

如何区分网络缓冲与模型延迟？

</details>

### 13. 实现与排错 (Implementation and debugging)

**Q43. Train loss near zero, validation loss high. Diagnose.**

训练损失接近零，验证损失高，如何排查？

<details>
<summary>进阶追问（Follow-up）</summary>

How do you design a final untouched test set?

怎样设计未接触的最终测试集？

</details>

**Q44. Full and cached logits diverge only with two-token chunks. Diagnose.**

仅两 token 分块时完整与缓存 logits 不同，如何排查？

<details>
<summary>进阶追问（Follow-up）</summary>

Why is equal generated text insufficient evidence?

为什么生成文本相同不足以证明？

</details>

**Q45. A single CPU median shows speedup. What evidence is required for a production claim?**

一个 CPU 中位数显示加速，生产宣称还需什么证据？

<details>
<summary>进阶追问（Follow-up）</summary>

When should a rollout be rolled back?

何时应回滚上线？

</details>

## 综合案例（Integrated Cases）

1. 24 GiB 剩余内存，4096 token 的 KV 载荷 512 MiB，计算容量上限、长度翻倍与 KV 头减半情形，解释工作区与生成预留。
2. 上线后 TTFT 正常、长上下文 p95 ITL 上升，设计同负载对照、排查路径与回滚门槛。
3. 两模型100任务分别成功80/90、成本100/180；计算每成功成本，要求至少成功88且通过延迟预算，说明如何选择。
4. JSON 在预算结束时截断，区分语法、语义、权限和恢复策略。

## 项目答辩与验收

五分钟展示 Mini GPT 的动机、架构、参数与缓存预算、一个手算、一个真实实验、失败分析和局限。每题按原理、推导、实现/验证、工程权衡、英文表达五项各0–2分。内部目标至少9/10且无零分；核心测试必须通过。分数不是公司的录取线。复习错误对应章节，换新实例延迟复测，完成至少三场独立英文模拟面试。

## 课程总结（Summary）

通过独立推导、实现、验证与排错证明准备程度。针对真实岗位 JD 再进行覆盖审计，不承诺录取。

[独立答案](Interview-Answers.CN.md#expanded-workbook)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [GQA paper](https://arxiv.org/abs/2305.13245)
- [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180)
