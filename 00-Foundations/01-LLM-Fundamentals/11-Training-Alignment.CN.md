# 第 11 课 — 大语言模型训练与对齐（LLM Training & Alignment）

[English](11-Training-Alignment.md) | [简体中文](11-Training-Alignment.CN.md)

[目录](README.CN.md) · [← 10](10-LM-Head-Softmax.CN.md) · [12 →](12-Inference-KV-Cache.CN.md)

## 概览（Overview）

前面已经学习模型如何计算下一 token 概率。本课研究参数怎样学习，以及基础语言模型如何成为能够遵循指令的助手。重点是 AI Engineer 必须掌握的训练目标、数据与评估；大规模分布式训练及完整强化学习实现留给后续 MLE/Infra 专项。

## 为什么要学（Motivation）

Prompting、RAG、Fine-tuning、Preference Optimization 解决不同问题。不理解其区别，可能用微调修复缺失的外部事实、泄露测试数据，或把低训练损失误认为可靠 Agent。理解对齐（Alignment）也有助于解释模型为何遵循格式、拒绝请求或偏好某个回答。

## 学习目标与课程提纲（Learning Objectives & Outline）

1. 追踪预训练的数据、标签、掩码与优化器更新。
2. 手算 token 损失和困惑度，含掩码批次。
3. 理解监督指令微调与偏好数据。
4. 比较 Reward-model RLHF、PPO、DPO、GRPO。
5. 推导 LoRA 低秩更新与内存权衡。
6. 选择适配策略，设计防数据泄漏的评估。

## Part 1 — 训练是生命周期，而非单一算法

常见流程包括语料收集过滤、分词器与检查点准备、自监督预训练（Pre-training）、监督微调（SFT）、偏好或强化学习后训练（Post-training）、评估和发布。实际模型可能迭代、组合或省略某些阶段。数据许可、隐私、去重、过滤与分布平衡贯穿全程。

预训练从广泛文本或其他 token 化模态学习条件分布；后训练使用精选任务和反馈调整行为；推理（Inference）固定权重运行模型。推理时提供检索证据改变的是上下文，而非参数。

## Part 2 — 下一 Token 训练、教师强制与掩码

四个 ID [a,b,c,d]，输入 [a,b,c]，目标 [b,c,d]。位置零根据 a 预测 b，位置一根据 a,b 预测 c，位置二根据 a,b,c 预测 d。训练时真实前缀已知（Teacher Forcing），因果掩码禁止各行看到未来目标，因此可并行前向计算。自由生成时前一步生成的 token 成为下一步输入，错误可能累积。

令 S 为计分位置集合，N 为其元素数量。每个计分 token 的负对数似然（Negative Log-Likelihood）为：

```math
L(\theta)=-\frac{1}{N}\sum_{t\in S}\ln p_\theta(x_{t+1}\mid x_{\le t}).
```

若目标概率为 [0.5,0.25,0.8]：

```math
\begin{aligned}
L&=-\frac{\ln0.5+\ln0.25+\ln0.8}{3}\\
&=\frac{\ln 10}{3}\approx0.767528,\\
\operatorname{PPL}&=e^L\approx2.154435.
\end{aligned}
```

困惑度（Perplexity）为平均 token NLL 的指数。相同计分设置下越低越好，但不同分词器、数据分布下不可直接比较。它不能衡量事实正确率或 Agent 成功率。

SFT 样本可能包含 System、User、Assistant 与结束标记。即使 Prompt 的目标位置不计入损失，它仍作为可见上下文。损失掩码（Loss Mask）与注意力掩码（Attention Mask）解决不同问题。教学目标流 [user_text,assistant_marker,answer,EOS] 可对应掩码 [0,0,1,1]，具体取决于模板设计；这里 EOS 计分。掩码应与移位后的标签对齐，而不是仅对齐输入数组。

若微批次 A 有两个计分 token、损失总和 2，B 有八个、损失总和 4，则合并损失为 $`\frac{2+4}{2+8}=0.6`$，而非 1 与 0.5 的平均 0.75。累积梯度应按照总计分 token 数归一化以匹配目标。无计分 token 时明确跳过或拒绝该批次，不能除以零。

## Part 3 — 优化（Optimization）

一次训练步骤包括前向计算、损失、反向传播、参数更新。Epoch 指遍历指定数据集一次，并不是所有流程固定 token 数。有效批大小取决于梯度累积、数据并行副本和采样方式。应报告实际 token 数、步数、计分位置。

SGD 使用学习率 eta 和梯度 g：

```math
\theta_{t+1}=\theta_t-\eta g_t.
```

Adam 保存梯度一阶及平方二阶的指数滑动平均。常见 AdamW 形式中，beta1、beta2 为系数，epsilon 防止除零，lambda 为权重衰减：

```math
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\hat m_t&=m_t/(1-\beta_1^t),\quad
\hat v_t=v_t/(1-\beta_2^t),\\
\theta_t&=(1-\eta_t\lambda)\theta_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\end{aligned}
```

乘法、平方、除法均逐元素。学习率预热（Warmup）在训练初期逐步增大学习率，衰减调度随后降低它；梯度裁剪（Gradient Clipping）在优化器处理之前限制梯度范数。这些措施不能修复错误标签或掩码。混合精度（Mixed Precision）减少部分存储与计算，但需要数值保护。训练内存包括权重、梯度、保存的激活和优化器状态。

## Part 4 — SFT 与 Instruction Tuning

基础模型预测续写，不一定针对遵循指令优化。监督微调使用 Prompt-Response 示范，例如用户要求结构化提取，助手返回经验证的 JSON。目标仍为 token 交叉熵，常常只计助手位置。指令微调（Instruction Tuning）使用混合指令任务塑造行为。

优质 SFT 数据需要明确响应契约，包含边界情况并覆盖目标任务分布。若所有示范都包含完美回答却没有拒答或无法回答的情况，模型可能在没有证据时也强行回答。应加入恰当的 No-answer 行为。不能让同一来源文档、近重复对话或生成的改写同时进入训练与留出评估；适当使用按来源或时间切分。

SFT 可以改进格式、领域模式和任务性能，但不是可靠的实时数据库或权限控制层。经常变化的私有事实应检索经授权的证据，而非编码进权重。同时评估通用能力退化和目标任务收益。

## Part 5 — 偏好学习与奖励模型 RLHF

偏好数据包含 Prompt x、偏好回答 y+ 和非偏好回答 y−。比较可来自人类或可验证规则，表示特定评分标准下的相对判断，而非普适真值。

奖励模型（Reward Model）为回答给出标量 r(x,y)。常见 Bradley–Terry 偏好模型：

```math
P(y^+\succ y^-\mid x)=\sigma(r(x,y^+)-r(x,y^-)),
\quad
L_{\mathrm{RM}}=-\ln P(y^+\succ y^-\mid x).
```

若奖励差为 1，偏好概率约 0.731，损失约 0.313。奖励模型学习排序，本身也可能存在偏差或被利用。

典型人类反馈强化学习（Reinforcement Learning from Human Feedback，RLHF）以 SFT 初始化，训练奖励模型，再从策略采样回答，在参考策略约束下提高期望奖励。一个示意目标：

```math
J(\theta)=\mathbb{E}_{x\sim D,\,y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
-\beta\,\mathbb{E}_x[D_{\mathrm{KL}}(\pi_\theta(\cdot|x)\|\pi_{\mathrm{ref}}(\cdot|x))].
```

KL 正则约束策略不要过度偏离参考，beta 控制权衡，却不能保证对齐。奖励投机（Reward Hacking）、分布偏移与奖励校准问题仍可能存在。

近端策略优化（Proximal Policy Optimization，PPO）是策略优化方法之一。对采样动作/token，定义新旧采样策略的概率比 rho 和估计优势 A。设旧策略为 pi_old、当前采样动作 a、状态 s，则概率比为：

```math
\rho=\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{old}}(a\mid s)}
```

最大化的裁剪代理目标为：

```math
L_{\mathrm{clip}}=\mathbb{E}\!\left[\min\big(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\big)\right].
```

若 A=1、rho=1.4、epsilon=.2，未裁剪项为 1.4，裁剪项为 1.2，最小值为 1.2。负优势的裁剪行为不同；该目标不是每次参数更新或 KL 散度的硬约束。实际 RLHF 还需优势估计、奖励处理、采样，通常还需要价值模型。本 AI Engineer 课程不要求实现分布式 PPO。

## Part 6 — DPO 与 GRPO

直接偏好优化（Direct Preference Optimization，DPO）使用固定偏好对与参考模型。标准目标不需要另行训练显式奖励模型，也不要求在线策略采样。定义策略的偏好对数概率差减参考差：

```math
m=\ln\frac{\pi_\theta(y^+|x)}{\pi_\theta(y^-|x)}
-\ln\frac{\pi_{\mathrm{ref}}(y^+|x)}{\pi_{\mathrm{ref}}(y^-|x)}.
```

```math
L_{\mathrm{DPO}}=-\ln\sigma(\beta m)
=\operatorname{softplus}(-\beta m).
```

若策略差为 2、参考差为 1、$`\beta=0.5`$，则 margin 为 1，损失约 .474077。零 margin 的损失为 $`\ln2`$。导数：

```math
\frac{\partial L_{\mathrm{DPO}}}{\partial m}
=-\beta\sigma(-\beta m).
```

梯度下降鼓励更大的相对偏好 margin。Completion 对数似然是条件 token 对数概率之和；必须保持掩码一致并考虑长度影响。DPO 不保证偏好回答绝对概率提高或事实错误消失。

组相对策略优化（Group Relative Policy Optimization，GRPO）为每个 Prompt 采样多个回答，通过组内相对奖励估计优势，原始形式不依赖单独训练的价值 Critic。设组奖励 $`r_i`$，简化归一化优势：

```math
A_i=\frac{r_i-\bar r}{s_r+\epsilon}.
```

奖励 [0,1,2]，采用总体标准差 $`\sqrt{2/3}`$，忽略 epsilon 时，优势约 [-1.224745,0,1.224745]。奖励完全相同则无相对区分信号。常见 GRPO 变体将该信号与策略比率优化、参考正则结合。可验证奖励适合能核对结果的任务，但可被利用的 Verifier 或错误评分标准也会奖励错误行为。多次采样增加计算。

| 方法 | 主要学习信号 | 区别 |
| --- | --- | --- |
| SFT | 示范 token | 学习目标回答 |
| Reward-model RLHF/PPO | 奖励与采样动作 | 通过 rollout 优化策略 |
| DPO | 偏好与非偏好对 | 直接相对目标 |
| GRPO | 组内相对采样奖励 | 原始形式无需独立 Critic |

## Part 7 — LoRA 与 QLoRA

全量微调（Full Fine-tuning）更新所有或大部分权重。低秩适配（Low-Rank Adaptation，LoRA）冻结形状 [out,in] 的基础矩阵 W，训练两个小矩阵：

```math
W'=W+\frac{\alpha}{r}BA,\quad
A\in\mathbb{R}^{r\times in},\quad B\in\mathbb{R}^{out\times r}.
```

更新秩最多为 r。4096 阶方阵、rank 8：

```math
N_{\mathrm{LoRA}}=8(4096+4096)=65{,}536,\qquad
N_{\mathrm{full}}=4096^2=16{,}777{,}216.
```

这是该层原始稠密权重数的约 0.390625%，不是整个模型的比例。常将一个因子初始化为零，使初始更新为零。冻结权重仍参与前向，Adapter 仍需要梯度、激活和优化器状态。有些服务会合并 Adapter 或动态选择不同 Adapter。Rank、alpha、目标层与数据影响质量。

QLoRA 将冻结基础权重以量化格式存储（原论文采用 4-bit NF4 和其他内存技术），以较高精度训练 Adapter。它减少基础权重存储，并非所有训练内存。Full FT、LoRA、QLoRA 需要在同样数据和合理预算下评估，不能保证效果相同。

## 综合实验与实现（Integrated Experiment）

使用共享 TinyLM 和 next_token_loss 验证标签移位及梯度。对固定种子的小序列训练几步，再在独立序列测试。重复序列的 Loss 下降只证明更新流程有效，不证明泛化。

```python
import torch
from fundamentals import TinyLM, next_token_loss, dpo_loss

torch.manual_seed(7)
model = TinyLM(vocab=16)
ids = torch.tensor([[1, 2, 3, 4]])
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
opt.zero_grad()
loss = next_token_loss(model, ids)
loss.backward()
opt.step()
assert torch.isfinite(loss)

chosen = torch.tensor([2.0], requires_grad=True)
rejected = torch.tensor([0.0])
d = dpo_loss(chosen, rejected, torch.tensor([1.0]),
             torch.tensor([0.0]), beta=.5)
assert torch.allclose(d, torch.tensor(.474077), atol=1e-6)
d.backward()
assert chosen.grad.item() < 0
```

偏好分数是合成的对数似然差，不代表真实偏好训练。将实验扩展为独立留出集、正确掩码、基础检查点、多随机种子、任务指标和失败样本记录。未运行不能报告结果。

## 工程实践

分别检查实验的标签移位、梯度和 DPO 差值。生产掩码损失应除以实际计分 token 数，跨小批次累积梯度时也需要保持这一分母。按来源与近重复内容隔离留出数据，检查续写掩码，并同时跟踪偏好准确率和任务回归。合成过拟合曲线只用于检验优化流程。

阅读共享实现中的 `next_token_loss and dpo_loss`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_shifted_loss_and_gradients
```


## 课程总结（Summary）

预训练学习 token 预测，SFT 学习示范，偏好与强化学习改变相对行为。教师强制、因果掩码和损失掩码职责不同。DPO 比较策略与参考的差，GRPO 使用组内相对奖励。LoRA 减少可训练权重，QLoRA 额外减少冻结权重存储。应按真实失败原因选择适配方式，在独立数据上验证。

## 知识检查（Knowledge Checks）

1. 对五个 token 移位标签，构建 Completion-only Loss Mask。
2. 手算两个不等长微批次的联合 token NLL。
3. 解释训练困惑度低为何不能证明事实准确。
4. margin=-1、$`\beta=0.5`$，计算 DPO 损失与梯度方向。
5. $`1024\times4096`$ 权重、rank 16，计算 LoRA 参数量。
6. 什么情况下用 RAG 而非微调？怎样分别评估？

## 面试题

1. 何时用 SFT，何时用偏好训练？如何检测虚假的损失下降？

[参考答案](Interview-Answers.CN.md#lesson-11)

## 一手参考资料

- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DPO](https://arxiv.org/abs/2305.18290)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300)
