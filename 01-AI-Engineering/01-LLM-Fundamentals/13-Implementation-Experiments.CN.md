# 第 13 课 — 实现与实验（Implementation & Experiments）

[English](13-Implementation-Experiments.md) | [简体中文](13-Implementation-Experiments.CN.md)

[目录](README.CN.md) · [← 12](12-Inference-KV-Cache.CN.md) · [14 →](14-Technical-Interview.CN.md)

## 原理

共享模型组合 token 查表、带 RoPE 的因果 GQA、前置归一化残差块及共享权重的输出层。先独立验证正确性，再测性能：手算小样例、比较 NumPy 与 SDPA，最后以相同权重和 ID 比较完整与分块 logits。脚本固定随机种子和 CPU 线程，通过一致性检查预热两条路径并轮换执行顺序。前缀回放（prefix replay）喂入预先确定的 ID，使每个长度下两条路径都处理同样的序列。

## 数学与手算

预填充 32 token、回放 64 步时，有缓存的路径在每层投影 32+64=96 个 token 位置；完整重算投影 32+sum(33…96)=4160 个位置。两条路径都需要对增长的前缀计算注意力。实验使用单样本、两层、两个 KV 头、每头宽 8、96 个位置和 float32，因此 KV 有效载荷为 24,576 字节。比较时结合绝对误差与相对容差，并定位首次不一致的位置。

## 工程实践

修改前先运行下方测试和实验。随后一次只改变一个因素，如序列长度或 KV 头数，换种子复跑，并报告延迟分布及环境。实验未实现 padding、分页分配、真实服务排队或分布式执行。缓存通过拼接增长，因此会复制旧状态。CPU 中位数测的是回放循环，不能推算 GPU 服务尾延迟或部署吞吐量。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

### 运行方法

在本章目录运行，需要 Python 3.10+。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python experiments.py
```

### 实测结果

14 项测试通过，其中 5 项为原有 bigram 测试。对每种 KV 头数，两个路径分别计时 8 次并报告中位数。

```text
Darwin arm64, torch=2.15.0, numpy=2.5.5
'banana banana': bytes=13, tokens=1
'中文 banana': bytes=13, tokens=8
KV heads=1: bytes=12288, max_abs=7.63e-06, prefix_recompute_ms=29.71, cached_ms=15.99
KV heads=2: bytes=24576, max_abs=7.63e-06, prefix_recompute_ms=29.85, cached_ms=15.89
KV heads=4: bytes=49152, max_abs=7.63e-06, prefix_recompute_ms=29.68, cached_ms=15.79
Repeated-sequence training loss: 38.7890 -> 0.0001
```

分词示例之一来自训练语料，其中 token 数只用于展示语料偏好。训练损失来自同一重复序列，未衡量泛化。缓存优势来自这个 CPU 设置和模型，且按 KV 头缩减的有效载荷可由公式解释。

## 面试题

1. 短提示下缓存基准测试比基线更慢，重做设计前应检查什么？

[参考答案](Interview-Answers.CN.md#lesson-13)

## 一手参考资料

- [PyTorch testing documentation](https://docs.pytorch.org/docs/stable/testing.html)
- [PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
