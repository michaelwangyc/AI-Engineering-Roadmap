# Lesson 11 — LLM Training & Alignment

[English](11-Training-Alignment.md) | [简体中文](11-Training-Alignment.CN.md)

[Index](README.md) · [← 10](10-LM-Head-Softmax.md) · [12 →](12-Inference-KV-Cache.md)

## Mechanism

Pretraining minimizes next-token negative log-likelihood on a corpus. Supervised fine-tuning (SFT) can score only assistant tokens while keeping user tokens visible as context. Reward-model RLHF learns preferences and then optimizes a policy with a reference constraint. Direct preference optimization (DPO) optimizes preference pairs via policy and reference log-probability differences. Group relative policy optimization (GRPO) estimates advantages with rewards relative to sampled groups. LoRA learns a low-rank weight update while freezing base weights.

## Math and worked example

For [a,b,c], input [a,b] pairs with targets [b,c]. Probabilities [.5,.25] imply mean loss −log(.125)/2≈1.040 and perplexity exp(loss)≈2.83. DPO minimizes −log σ(β[(log π(y⁺)−log π(y⁻))−(log π_ref(y⁺)−log π_ref(y⁻))]), with all likelihoods conditioned on the same prompt. If policy gap is 2, reference gap 1 and β=.5, the loss is about .474. At zero margin it is log 2.

## Engineering practice

Inspect the lab's shifts, gradients and DPO margin separately. A production masked loss should divide by the count of scored tokens, including across microbatches when accumulating gradients. Hold out data by source and near-duplicates, inspect completion masks, and track preference accuracy alongside task-specific regressions. An overfit synthetic trace verifies optimization plumbing only.

Trace `next_token_loss and dpo_loss` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_shifted_loss_and_gradients
```

## Derive the preference signal

Let the margin m be the policy's log-probability gap minus the reference gap. The loss is softplus(−βm). Its derivative with respect to m is −βσ(−βm), so gradient descent increases the margin, with smaller gradients for already confident pairs. Reference scores stay fixed. Completion likelihood is the sum of completion-token log-probabilities, which makes completion length and consistent token masking relevant to comparisons.

For a dense matrix W:[out,in], LoRA uses an update BA where A:[r,in] and B:[out,r], often scaled by α/r. A rank-8 update to a 4096-square layer trains 65,536 parameters versus 16,777,216 in the dense matrix. The frozen base still participates in the forward pass. Under GRPO, several completions per prompt provide within-group reward baselines, so reward design, sampling cost and high-variance groups matter.

## Interview questions

1. When would you use SFT versus preference tuning? How would you detect a spurious reduction in loss?

[Answer key](Interview-Answers.md#lesson-11)

## Primary references

- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DPO](https://arxiv.org/abs/2305.18290)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300)
