# 第 11 课 — 大语言模型训练与对齐（LLM Training & Alignment）

[English](11-Training-Alignment.md) | [简体中文](11-Training-Alignment.CN.md)

[目录](README.CN.md) · [← 10](10-LM-Head-Softmax.CN.md) · [12 →](12-Inference-KV-Cache.CN.md)

## 原理

预训练在语料上最小化下一个 token 的负对数似然。监督微调（supervised fine-tuning，SFT）可只评价助手 token，用户 token 仍作为可见上下文。基于奖励模型的人类反馈强化学习（RLHF）学习偏好，再按参考策略约束优化策略。直接偏好优化（DPO）用策略与参考模型的对数概率差训练偏好对。组相对策略优化（GRPO）用采样组内的相对奖励估计优势。LoRA 冻结基础权重并学习低秩更新。

## 数学与手算

对 [a,b,c]，输入 [a,b] 对齐目标 [b,c]。若概率为 [.5,.25]，平均损失 −log(.125)/2≈1.040，困惑度（perplexity）exp(loss)≈2.83。DPO 最小化 −log σ(β[(log π(y⁺)−log π(y⁻))−(log π_ref(y⁺)−log π_ref(y⁻))])，所有似然均以同一提示为条件。若策略差为 2、参考差为 1、β=.5，损失约 .474；差值为零时损失为 log 2。

## 工程实践

分别检查实验的标签移位、梯度和 DPO 差值。生产掩码损失应除以实际计分 token 数，跨小批次累积梯度时也需要保持这一分母。按来源与近重复内容隔离留出数据，检查续写掩码，并同时跟踪偏好准确率和任务回归。合成过拟合曲线只用于检验优化流程。

阅读共享实现中的 `next_token_loss and dpo_loss`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_shifted_loss_and_gradients
```

## 推导偏好信号

设差值 m 为策略对数概率差减去参考差。损失为 softplus(−βm)，对 m 的导数为 −βσ(−βm)。因此梯度下降会提高差值，对已经很有把握的样本对梯度较小。参考分数固定。续写似然取各续写 token 的对数概率之和，所以比较时应注意续写长度及掩码一致性。

对稠密矩阵 W:[out,in]，LoRA 使用更新 BA，其中 A:[r,in]、B:[out,r]，常按 α/r 缩放。4096 阶方阵采用秩 8 更新时，训练 65,536 个参数，稠密矩阵则有 16,777,216 个。冻结的基础权重仍参与前向。在 GRPO 中，同一提示的多份续写提供组内奖励基线，因此奖励设计、采样开销和高方差组都会影响训练。

## 面试题

1. 何时用 SFT，何时用偏好训练？如何检测虚假的损失下降？

[参考答案](Interview-Answers.CN.md#lesson-11)

## 一手参考资料

- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DPO](https://arxiv.org/abs/2305.18290)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300)
