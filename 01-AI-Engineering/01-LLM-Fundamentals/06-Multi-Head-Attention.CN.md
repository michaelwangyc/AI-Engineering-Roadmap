# 第 06 课 — 多头注意力（Multi-Head Attention）

[English](06-Multi-Head-Attention.md) | [简体中文](06-Multi-Head-Attention.CN.md)

[目录](README.CN.md) · [← 05](05-Self-Attention.CN.md) · [07 →](07-Transformer-Block.CN.md)

## 概览（Overview）

第 05 课每个查询只有一组注意力权重。多头注意力（Multi-Head Attention，MHA）并行计算多个可学习的注意力分布，再组合输出。本课追踪完整张量变化，并推导 MHA、MQA、GQA 的参数量与缓存开销。

## 为什么要学（Motivation）

现代大模型推理容量常常取决于 KV Head 数量，而不只是 Query Head 或总参数量。理解头的布局才能阅读模型配置、估算显存，以及排查错误 reshape 和缓存问题。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 理解多个学习子空间的作用。
2. 追踪投影、reshape、转置、注意力、拼接、输出投影。
3. 手算两头注意力完整实例。
4. 推导参数量，比较 MHA、MQA、GQA。
5. 阅读共享代码并验证头的排列及缓存大小。

## Part 1 — 为什么需要多个头？

单头注意力（Single-Head Attention）为每个查询计算一组来源位置概率，对某个值向量的所有通道使用相同的标量权重。多头可以拥有不同投影和不同分布，因此能够同时聚合不同信息。例如一个头可能偏向附近 token，另一个头偏向远处 token，但这只是可能的行为，不保证每个头都能被赋予人类可读的固定职责。

设模型宽度为 d，查询头数为 H，传统等宽设计的单头宽度 $`d_h=d/H`$。每个头学习属于自己的 Q/K/V 投影。总宽度固定时，多头并不意味着有 H 套完整宽度的注意力网络。

## Part 2 — 完整张量路径

假设批大小 B、序列长度 T、模型宽度 $`d=768`$、H=12、$`d_h=64`$。普通 MHA 的合并或独立投影生成三个形状为 $`[B,T,d]`$ 的张量：

```math
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad W_Q,W_K,W_V\in\mathbb{R}^{d\times d}.
```

将最后一维拆成头和头宽，再交换时间与头轴：

```math
[B,T,768]\longrightarrow[B,T,12,64]\longrightarrow[B,12,T,64].
```

每个头 h 独立计算：

```math
O_h=\operatorname{softmax}\left(\frac{Q_hK_h^\top}{\sqrt{d_h}}+M\right)V_h.
```

这里 K 的转置指最后两个轴。每头输出 [B,T,64]，注意力分数整体形状为 [B,12,T,T]。将各头输出沿通道维拼接，再执行输出投影（output projection）：

```math
Y=\operatorname{Concat}(O_1,\ldots,O_H)W_O,\qquad W_O\in\mathbb{R}^{d\times d}.
```

实际操作需要把 $`[B,H,T,d_h]`$ 转回 $`[B,T,H,d_h]`$，再 reshape 为 $`[B,T,d]`$。如果直接 reshape 头在前的张量，可能在形状正确的情况下混淆不同位置。输出投影融合各头特征并恢复残差流宽度。

## Part 3 — 两头注意力手算

取 T=2、d=2、H=2、$`d_h=1`$：

```math
X=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad W_Q=W_K=I_2,\quad W_V=\begin{bmatrix}2&0\\0&4\end{bmatrix},\quad W_O=I_2.
```

头 1 接收第一列，头 2 接收第二列：

```math
Q_1=K_1=\begin{bmatrix}1\\0\end{bmatrix},\ V_1=\begin{bmatrix}2\\0\end{bmatrix},\qquad Q_2=K_2=\begin{bmatrix}0\\1\end{bmatrix},\ V_2=\begin{bmatrix}0\\4\end{bmatrix}.
```

$`d_h=1`$，因此缩放因子为 1。加因果掩码后：

```math
S_1+M=\begin{bmatrix}1&-\infty\\0&0\end{bmatrix},\quad S_2+M=\begin{bmatrix}0&-\infty\\0&1\end{bmatrix}.
```

```math
A_1=\begin{bmatrix}1&0\\0.5&0.5\end{bmatrix},\quad A_2=\begin{bmatrix}1&0\\\frac{1}{1+e}&\frac e{1+e}\end{bmatrix}.
```

```math
O_1=\begin{bmatrix}2\\1\end{bmatrix},\quad O_2\approx\begin{bmatrix}0\\2.924234\end{bmatrix},\quad Y\approx\begin{bmatrix}2&0\\1&2.924234\end{bmatrix}.
```

第二个查询在两个头中产生不同的权重。注意这并不是第 05 课的单头答案，因为拆分改变了分数及其归一化。此处头宽为 1 便于计算；共享实验为支持 RoPE 使用偶数头宽。

## Part 4 — MHA、MQA 与 GQA

设 $`H_q`$ 个查询头、$`H_{kv}`$ 个 KV 头，$`d_h=d/H_q`$，且 $`H_q`$ 必须能被 $`H_{kv}`$ 整除（即 $`H_q\bmod H_{kv}=0`$）。MHA 中 $`H_{kv}=H_q`$；多查询注意力（Multi-Query Attention，MQA）使用一个 KV 头；分组查询注意力（Grouped-Query Attention，GQA）让一组查询头共用一个 KV 头。查询头编号从 0 开始：

```math
g=\frac{H_q}{H_{kv}},\qquad \operatorname{kv}(h)=\left\lfloor\frac{h}{g}\right\rfloor.
```

若 $`H_q=4`$、$`H_{kv}=2`$，查询头 0、1 使用 KV 头 0，查询头 2、3 使用 KV 头 1。每个查询头仍拥有独立的 Q 和注意力分布。分数行数不会随 KV Cache 等比例减少。

忽略偏置，Q 和输出投影各有 $`d^2`$ 参数，K、V 各有 $`d\times H_{kv}\times d_h`$ 个参数：

```math
N_{\mathrm{attn}}=2d^2+2dH_{kv}d_h.
```

以 $`d=32`$、$`H_q=4`$、$`d_h=8`$ 为例：

| 架构 | KV 头数 | Q+K+V+O 参数量 | 每 token 每层 KV 标量数 |
| --- | ---: | ---: | ---: |
| MHA | 4 | 4096 | 64 |
| GQA | 2 | 3072 | 32 |
| MQA | 1 | 2560 | 16 |

若模型有 L 层、T 个 token、B 条序列、每标量 s 字节，缓存有效载荷为：

```math
M_{\mathrm{KV}}=2BLTH_{kv}d_hs.
```

例：B=1、L=32、T=4096、$`H_q=32`$、$`d_h=128`$、FP16（s=2）。MHA 需要 2 GiB，8 个 KV 头的 GQA 需要 512 MiB，MQA 需要 64 MiB。不计运行时工作区、分配器开销和模型权重。查询仍需读取历史。实际效果和速度必须测量：减少 KV 头可降低参数和缓存载荷，但内核复用效率和模型训练都会影响吞吐量及质量。

## Part 5 — 实现与实验设计

阅读 fundamentals.py 的 Attention.forward。Q 投影输出宽度 d，K/V 输出宽度 $`H_{kv}\times d_h`$，reshape 和 transpose 将头移到时间维之前。实现旋转 Q/K、追加紧凑 KV Cache，再用 repeat_interleave 扩展 K/V 供 SDPA 使用。这是教学实现；优化内核可能直接使用共享 KV 而不进行扩展。先用以下样例验证张量排列：

```python
import torch

x = torch.arange(12).reshape(1, 3, 4)
heads = x.reshape(1, 3, 2, 2).transpose(1, 2)
assert heads[0, 0, 1].tolist() == [4, 5]
assert heads[0, 1, 1].tolist() == [6, 7]
restored = heads.transpose(1, 2).reshape_as(x)
assert torch.equal(x, restored)
```

再用现有 cached-chunks 测试检查完整前缀与增量 logits 是否一致。在 experiments.py 中固定查询头数，比较 KV 头数 1、2、4 的缓存字节数。独立初始化的网络不同，应比较理论载荷及各模型内部的正确性，不能假装只改变 KV 头就能公平比较任务准确率。基准测试需预热、重复测量，并记录硬件和数据类型。

## 工程实践

在 LlamaAttention 中追踪 reshape、头维度转置、KV 分组和输出展平。实验存储紧凑 KV，但调用 SDPA 时会复制 KV，可能分配中间张量。实际吞吐量受内核及共享 KV 的复用效率影响。可以给每个头放入不同的哨兵值来检查拆分和拼接。

阅读共享实现中的 `Attention`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## 课程总结（Summary）

MHA 在多个可学习子空间中产生独立注意力分布，拼接后执行输出投影。GQA 和 MQA 在保留查询头的同时共享 KV 头。KV Cache 有效载荷与 KV 头数成正比。张量正确性和性能需要分别验证。

## 知识检查（Knowledge Checks）

1. $`d=1024`$、$`H_q=16`$、$`H_{kv}=4`$ 时，推导各投影和头张量形状及参数量。
2. 该配置下查询头 13 使用哪个 KV 头？
3. 为什么 GQA 不会自动将稠密注意力算术量降为四分之一？
4. 设计带独特哨兵值（sentinel value）的测试，检测合并头时遗漏转置的错误。

## 面试题

1. GQA 如何减少推理内存？它会减少注意力权重的行数吗？

[参考答案](Interview-Answers.CN.md#lesson-06)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [Grouped-query attention](https://arxiv.org/abs/2305.13245)
- [Llama attention source](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/llama/modeling_llama.py)
