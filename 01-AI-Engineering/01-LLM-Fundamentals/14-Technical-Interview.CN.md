# 第 14 课 — 大语言模型技术面试（LLM Technical Interview）

[English](14-Technical-Interview.md) | [简体中文](14-Technical-Interview.CN.md)

[目录](README.CN.md) · [← 13](13-Implementation-Experiments.CN.md)

## 原理

安排限时模拟面试：10 分钟推导模型路径和形状，15 分钟实现因果注意力，10 分钟诊断缓存解码，10 分钟选择服务方案。全程用英文表达。先说明假设，用最小样例检查结果，再说出哪项测量可能推翻每个决策。

## 数学与手算

案例：加载权重后服务还剩 24 GiB。若每个序列的 KV 有效载荷为 512 MiB，算术上限是 48 个并发序列。若 p95 提示长一倍，每序列有效载荷也翻倍，上限降至 24。运行时工作区、碎片、生成增长和调度目标会降低实际接纳上限。再手算 KV 头数减半后的结果。

## 工程实践

用经过测试的模型练习排错。在临时副本中把解码位置偏移改为零，找到首次失败的一致性断言，说明缓解措施和回归测试。随后设计模型对比，固定留出任务组合、延迟目标、有效输出定义和每成功请求成本。对原理、数学与形状、实现与验证、工程取舍以及英文表达各打 0–2 分。未通过的部分换新数字重新练习。

阅读共享实现中的 `TinyLM and causal_attention`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## 面试题

1. 上线后 TTFT 正常，但长上下文的 p95 逐 token 间延迟上升，如何调查？何时回滚？
2. 推导 [B,T,d] 输入、H_q 个查询头、H_kv 个 KV 头的完整形状。解释哪些张量随 T 二次增长。
3. 写出朴素因果注意力。设计三项测试来覆盖维度、掩码和数值稳定性。
4. 结构化输出在预算结束时被截断。你如何在服务端区分语法错误、截断和字段语义错误？

[参考答案](Interview-Answers.CN.md#lesson-14)

## 一手参考资料

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [GQA paper](https://arxiv.org/abs/2305.13245)
- [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180)
