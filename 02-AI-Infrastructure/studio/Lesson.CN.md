# I01.03 · 批处理何时有用？

[English](Lesson.md) · [简体中文](Lesson.CN.md) · [Course](../Course.CN.md) · [Index](../README.CN.md)

服务工程师建议每次投影前等齐 16 个请求。同事反对，每位用户只需要一行结果。两个人都可能有道理。这节 100 分钟实验课要决定该优化哪只时钟，推导可检验的性能上界，再用 CPU 实测质疑它。

## 1 · 先预测再测量（10 分钟）

先读 [F03 第 15 节](../../00-Foundations/03-Computer-Systems/15-Arithmetic-Intensity-and-Roofline.CN.md)。在时间轴上标出到达、派发和完成，圈出首个请求看到的时间。然后把派发至完成的区间除以批量。哪个量包含等待其他请求的时间？先写下两者的变化预测。

## 2 · 把存储边界画在纸上（20 分钟）

Decode 时从 B 条活跃序列各取一个隐向量，叠成 B 行 d 列的 X。乘共享的 d 行 d 列权重 W，输出 Y 仍为 B 行 d 列。每个输出是长度 d 的点积。按一次乘加计两次浮点操作得到惯用工作量 F。若每个点积严格计 d−1 次加法，数值会略小。

在慢存储和快速本地存储之间选一条边界。假设 X、W 起初在慢侧，Y 写回一次，无需读取旧 Y。每元素 s 字节。读 Bd 个输入，整批共读一次 d² 个权重，写 Bd 个输出。这是理想必要流量 Q。若权重无法跨行复用，每次额外跨界都要计入。
```math
F=2Bd^2,\qquad Q=s(d^2+2Bd),\qquad I=\frac{F}{Q}=\frac{2Bd}{s(d+2B)}
```

算术强度（Arithmetic Intensity）I 的单位为 FLOP/byte。B 远小于 d 时，B 翻倍几乎不改变分母。B 很大时输入输出流量主导，I 趋近 d/s。一个请求的输出无法由另一个请求分摊。

## 3 · 推导拐点（20 分钟）

设想峰值 P=100 GFLOP/s、带宽 H=20 GB/s 的假想处理器，采用十进制单位。统一单位后，计算至少耗时 F/P，搬运至少耗时 Q/H。即便完美重叠也得等较慢者。用工作量除以这个最大时间就得到较小速率。令两速率相等，得到拐点强度 R=P/H=5 FLOP/byte。
```math
T\ge\max(F/P,Q/H),\qquad F/T\le\min(P,HI)
```

```math
2Bd\ge Rs(d+2B)\quad\Longrightarrow\quad B\ge\frac{Rsd}{2(d-Rs)}\quad(d>Rs)
```

取 d=1024、FP32 的 s=4，阈值 20480/2008≈10.20，向上取整得 11。B=1 时 F=2,097,152，Q=4,202,496 字节，强度 0.499 FLOP/byte。B=16 时 F=33,554,432，Q=4,325,376 字节，强度 7.76 FLOP/byte。性能上界分别是 9.98 和 100 GFLOP/s。若 d≤Rs，有限批量永远到不了拐点。运行前先解释原因。

## 4 · 主动破坏假设（25 分钟）

从空函数开始，输入 B 和 d。写两个版本的字节计数，分别跨行共享权重和每行重读。先测试 B=1，再打开[参考实现](batching.py)。只改变复用条件。当 Q 变成 sB(d²+2d)，比值中的 B 被约掉。脚本复用 F03 的 roofline 并输出两组预测。可选实测使用 [Infra 环境](../README.CN.md)。
```bash
cd 02-AI-Infrastructure/studio
python3 -B -m unittest -v
python3 -B batching.py
python3 -B batching.py --bench
```

阅读[四个测试](test_batching.py)。为什么同时测 10 与 11？错误的取整规则也可能通过 1 和 64。实测固定同一权重矩阵，预分配输出，计时前与双精度基准比较。反复使用会预热缓存。要研究流式内存访问，还需让工作集大于对应缓存并独立测量流量。

## 5 · 答辩服务决策（25 分钟）

Apple M2 Pro CPU，PyTorch 2.15.0，PyTorch 线程数设为一，FP32，种子 7，W 为 1024 阶方阵。每种批量预热 5 次，计时 30 次，取 perf_counter_ns 中位数。首列为行数，末列用整批中位数除以行数。

| B | Batch µs | µs / row |
|---:|---:|---:|
| 1 | 13.041 | 13.041 |
| 8 | 31.083 | 3.885 |
| 16 | 34.729 | 2.171 |
| 64 | 110.604 | 1.728 |

第一位用户无法在 2.171 微秒后离开。整批结束后才能取得 16 个结果。若首个请求等了 20 微秒才凑齐，以 34.729 微秒的一次执行为例，到达后 54.729 微秒才完成。尚未计入其他层就错过 50 微秒目标。这个示例加法不能估算尾部分位数。

提交时间轴、两种流量模型，以及一个能发现权重重复计数的测试。阅读 MiniVLLM 的 [engine.py](../../06-Projects/MiniVLLM/engine.py)，标出变长序列在哪里使纯投影模型失效。下一模块 I02 将研究硬件通道实际读取的字节是否符合预测。

**Defense** · Why does a measured rate above 100 GFLOP/s leave the derivation intact? What would falsify the model on a specific device? Derive the first batch reaching the ridge for two-byte storage while holding both ceilings fixed.

[答辩参考答案](Solutions.CN.md)
