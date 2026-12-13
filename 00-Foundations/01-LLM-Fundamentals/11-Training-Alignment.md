# Lesson 11 — LLM Training & Alignment

[English](11-Training-Alignment.md) | [简体中文](11-Training-Alignment.CN.md)

[Index](README.md) · [← 10](10-LM-Head-Softmax.md) · [12 →](12-Inference-KV-Cache.md)

## Overview

We have learned how a model computes next-token probabilities. Now we study how its parameters are learned and how a base language model becomes an instruction-following assistant. This lesson emphasizes the objectives, data and evaluation choices an application engineer must understand; large-scale distributed training and full reinforcement-learning implementation belong to the later MLE/Infra tracks.

## Why learn this?

Prompting, RAG, fine-tuning and preference optimization solve different problems. An engineer who cannot distinguish them may fine-tune to fix missing external facts, accidentally leak evaluation data, or mistake a low training loss for a reliable agent. Understanding alignment also helps explain why a model may follow a format, refuse a request or prefer one answer to another.

## Learning objectives and lesson outline

1. Follow pretraining data, labels, masks and optimizer updates.
2. Calculate token-level loss and perplexity, including masked batches.
3. Understand supervised instruction tuning and preference datasets.
4. Compare reward-model RLHF, PPO, DPO and GRPO.
5. Derive LoRA's low-rank update and memory trade-offs.
6. Choose an adaptation strategy and design leakage-resistant evaluation.

## Part 1 — Training is a lifecycle, not one algorithm

A common pipeline is corpus collection and filtering, tokenizer/checkpoint preparation, self-supervised pretraining, supervised fine-tuning (SFT), preference or reinforcement-learning post-training, evaluation and release. Real models can iterate, combine or omit stages. Data licensing, privacy, deduplication, filtering and distribution balance matter throughout.

Pretraining learns a conditional distribution from broad text or other tokenized modalities. Post-training uses curated tasks and feedback to shape behavior. Inference holds weights fixed and runs the learned model. Providing retrieved evidence at inference changes the context, not the parameters.

## Part 2 — Next-token training, teacher forcing and masks

For a sequence of four IDs [a,b,c,d], use inputs [a,b,c] and targets [b,c,d]. Position zero predicts b from a; position one predicts c from a,b; position two predicts d from a,b,c. During training the true prefix is available (teacher forcing), and the causal mask prevents a row from observing future targets. All positions can be computed in a parallel forward pass. During free-running generation the previous generated token becomes part of the next input, so errors can compound.

Let S be the set of scored positions and N its cardinality. The negative log likelihood per scored token is

```math
L(\theta)=-\frac{1}{N}\sum_{t\in S}\ln p_\theta(x_{t+1}\mid x_{\le t}).
```

For target probabilities [0.5,0.25,0.8],

```math
\begin{aligned}
L&=-\frac{\ln0.5+\ln0.25+\ln0.8}{3}\\
&=\frac{\ln 10}{3}\approx0.767528,\\
\operatorname{PPL}&=e^L\approx2.154435.
\end{aligned}
```

Perplexity is the exponential of mean token NLL; lower is better on the same scoring setup, but different tokenizers and data distributions make direct comparison unreliable. It does not measure factual correctness or agent success.

In SFT, an example may contain system, user, assistant and end-of-turn tokens. The prompt tokens remain visible as context, even if their target positions are excluded from the loss. A loss mask and an attention mask solve different problems. For a toy target stream [user_text,assistant_marker,answer,EOS], the loss mask might be [0,0,1,1] depending on the intended template; EOS is scored here. Align the mask with shifted labels, not merely the input array.

If microbatch A has two scored tokens with loss sum 2, and microbatch B has eight with loss sum 4, the combined loss is $`\frac{2+4}{2+8}=0.6`$, not the mean of 1 and 0.5 (0.75). Normalize accumulated gradients by the total scored token count to match the desired objective. If no token is scored, reject or explicitly skip that batch rather than dividing by zero.

## Part 3 — Optimization

A training step runs forward, computes loss, runs backpropagation, and updates weights. An epoch is a traversal of a defined dataset, not a fixed number of tokens for every pipeline. Effective batch size includes gradient accumulation and data-parallel replicas under the chosen sampling scheme. Report actual tokens, steps and scored positions.

For SGD, with learning rate eta and gradient g:

```math
\theta_{t+1}=\theta_t-\eta g_t.
```

Adam maintains exponentially moving first and second moments. In a common AdamW formulation, with moment coefficients beta1, beta2, epsilon and weight decay lambda:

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

Products, squares and divisions are elementwise. Learning-rate warmup gradually increases step size early in training; decay schedules later reduce it. Gradient clipping limits the norm of an update signal before optimizer processing. These controls do not fix mislabeled data or faulty masks. Mixed precision reduces some storage/compute but needs numerical safeguards. Training memory includes weights, gradients, saved activations and optimizer state.

## Part 4 — Supervised fine-tuning and instruction tuning

A base model predicts continuations; it is not necessarily optimized to obey instructions. SFT trains on prompt-response demonstrations, such as a user asking for structured extraction and an assistant returning a verified JSON object. The objective is still token cross-entropy, often only on assistant positions. Instruction tuning uses a mixture of instruction tasks to shape behavior.

A good SFT dataset defines the exact response contract, includes edge cases and covers the desired task distribution. If every demonstration contains perfect answers but no abstentions, the model may learn to answer when evidence is absent. Include appropriate no-answer behavior. Avoid placing the same source document, near-duplicate conversation or generated paraphrase in both training and held-out evaluation. Use source-based or time-based splits when relevant.

SFT can improve format, domain-specific patterns and task performance. It is not a dependable live database or access-control layer. For frequently changing private facts, retrieve authorized evidence rather than encoding them into weights. Evaluate general capability regressions as well as target-task gains.

## Part 5 — Preference learning and reward-model RLHF

Preference data consists of a prompt x, a preferred response y+ and a dispreferred response y−. Comparisons can come from humans or verified criteria. They express relative judgments under a rubric, not absolute universal truth.

A common reward model assigns scalar r(x,y). Under a Bradley–Terry preference model,

```math
P(y^+\succ y^-\mid x)=\sigma(r(x,y^+)-r(x,y^-)),
\quad
L_{\mathrm{RM}}=-\ln P(y^+\succ y^-\mid x).
```

If the reward gap is 1, predicted preference probability is about 0.731 and loss about 0.313. The reward model learns to rank responses and can itself be biased or exploited.

A typical reward-model RLHF pipeline uses SFT as initialization, learns a reward model, then samples responses from a policy and improves expected reward with a reference-policy constraint. An illustrative objective is

```math
J(\theta)=\mathbb{E}_{x\sim D,\,y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
-\beta\,\mathbb{E}_x[D_{\mathrm{KL}}(\pi_\theta(\cdot|x)\|\pi_{\mathrm{ref}}(\cdot|x))].
```

KL regularization discourages moving too far from a reference; beta controls that trade-off. It does not ensure alignment. Reward hacking, distribution shift and poor reward calibration remain possible.

PPO (Proximal Policy Optimization) is one policy optimization method. At a sampled action/token, define the probability ratio rho between new and old sampling policies and estimated advantage A. For sampled action a and state s, the probability ratio is:

```math
\rho=\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{old}}(a\mid s)}
```

Its clipped surrogate (to maximize) is

```math
L_{\mathrm{clip}}=\mathbb{E}\!\left[\min\big(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\big)\right].
```

For A=1, rho=1.4, epsilon=.2, the unclipped term is 1.4 and the clipped term 1.2, so the minimum is 1.2. With negative advantage the clipping behavior differs; this is not a hard guarantee on every parameter update or the KL divergence. Practical RLHF also needs advantage estimates, reward handling, rollout sampling and often a value model. We do not implement distributed PPO in the AI Engineer track.

## Part 6 — DPO and GRPO

Direct Preference Optimization (DPO) uses fixed preference pairs and a reference model. It does not require a separately trained explicit reward model or on-policy rollouts for its standard objective. For one pair define the policy preference gap minus the reference gap:

```math
m=\ln\frac{\pi_\theta(y^+|x)}{\pi_\theta(y^-|x)}
-\ln\frac{\pi_{\mathrm{ref}}(y^+|x)}{\pi_{\mathrm{ref}}(y^-|x)}.
```

```math
L_{\mathrm{DPO}}=-\ln\sigma(\beta m)
=\operatorname{softplus}(-\beta m).
```

If the policy gap is 2, reference gap 1, and $`\beta=0.5`$, the margin is 1 and loss is -ln(sigmoid(.5))≈.474077. At zero margin the loss is ln2. Its derivative is

```math
\frac{\partial L_{\mathrm{DPO}}}{\partial m}
=-\beta\sigma(-\beta m).
```

Gradient descent encourages a larger relative preference margin. Completion log likelihood sums conditional token log probabilities; preserve consistent masking and account for length effects. DPO does not guarantee that absolute preferred-response probability increases or factual errors disappear.

Group Relative Policy Optimization (GRPO) samples several responses per prompt and estimates a relative reward signal within the group rather than relying on a separately trained value critic in the original formulation. For group rewards $`r_i`$, a simplified normalized advantage is

```math
A_i=\frac{r_i-\bar r}{s_r+\epsilon}.
```

For [0,1,2], using population standard deviation $`\sqrt{2/3}`$ and negligible epsilon, advantages are approximately [-1.224745,0,1.224745]. Equal rewards provide no relative discrimination under this formula. GRPO combines such signals with policy-ratio optimization and reference regularization in common variants. Verifiable rewards are useful for tasks with checkable outcomes, but an exploitable verifier or poorly specified rubric can reward wrong behavior. Sampling multiple completions adds compute.

| Method | Main learning signal | Distinguishing feature |
| --- | --- | --- |
| SFT | Demonstration tokens | Learn desired responses |
| Reward-model RLHF/PPO | Reward and sampled actions | Optimize a policy with rollouts |
| DPO | Preferred/dispreferred pairs | Direct relative objective |
| GRPO | Group-relative sampled rewards | Relative advantage without separate critic in original design |

## Part 7 — LoRA and QLoRA

Full fine-tuning updates all or most model weights. Low-Rank Adaptation (LoRA) freezes a base matrix W of shape [out,in] and trains two smaller matrices:

```math
W'=W+\frac{\alpha}{r}BA,\quad
A\in\mathbb{R}^{r\times in},\quad B\in\mathbb{R}^{out\times r}.
```

The update has rank at most r. For a square 4096 layer with rank 8,

```math
N_{\mathrm{LoRA}}=8(4096+4096)=65{,}536,\qquad
N_{\mathrm{full}}=4096^2=16{,}777{,}216.
```

This is about 0.390625% of that layer's dense weight count, not of the entire model. Often one factor starts at zero so the initial update vanishes. The base participates in forward computation; adapters still need gradients, activations and optimizer state. Some serving systems merge the adapter into weights or select adapters dynamically. Rank, alpha, target layers and data affect quality.

QLoRA stores the frozen base in a quantized representation (the original method uses 4-bit NF4 and additional memory techniques), while training adapters at higher precision. Quantization reduces base storage, not all training memory. Full FT, LoRA and QLoRA must be evaluated on the same data and appropriate budgets. There is no universal guarantee of equal quality.

## Integrated experiment and implementation

The shared TinyLM and next_token_loss let you verify shifted labels and gradients. Use a small fixed-seed toy sequence, train for a few steps, then test on a distinct sequence. A falling repeated-sequence loss demonstrates that updates work, not generalization.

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

The preference scores are synthetic log-likelihood differences; they are not a preference training run. Extend the experiment with a held-out dataset, correct masks, baseline checkpoint, multiple seeds, task-specific metrics and a record of failed examples. Do not report results before running it.

## Engineering practice

Inspect the lab's shifts, gradients and DPO margin separately. A production masked loss should divide by the count of scored tokens, including across microbatches when accumulating gradients. Hold out data by source and near-duplicates, inspect completion masks, and track preference accuracy alongside task-specific regressions. An overfit synthetic trace verifies optimization plumbing only.

Trace `next_token_loss and dpo_loss` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_shifted_loss_and_gradients
```


## Summary

Pretraining learns token prediction; SFT learns demonstrations; preference and reinforcement methods shape relative behavior. Teacher forcing, causal masks and loss masks serve distinct roles. DPO compares policy and reference gaps, while GRPO uses group-relative reward signals. LoRA reduces trainable weight count; QLoRA additionally reduces frozen base storage. Choose adaptation based on the actual failure mode and validate on independent data.

## Knowledge checks

1. Shift the labels of five tokens and construct a completion-only loss mask.
2. Compute combined token NLL from two unequal microbatches.
3. Explain why low training perplexity does not prove factual accuracy.
4. Compute DPO loss and gradient sign for margin -1 and beta .5.
5. Calculate LoRA parameters for a $`1024\times4096`$ weight and rank 16.
6. Explain when to use RAG rather than fine-tuning, and how to evaluate each.

## Interview questions

1. When would you use SFT versus preference tuning? How would you detect a spurious reduction in loss?

[Answer key](Interview-Answers.md#lesson-11)

## Primary references

- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DPO](https://arxiv.org/abs/2305.18290)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300)
