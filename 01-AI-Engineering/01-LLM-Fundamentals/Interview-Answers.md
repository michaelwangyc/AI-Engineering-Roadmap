# Interview answer key

[English](Interview-Answers.md) | [简体中文](Interview-Answers.CN.md)

[Chapter index](README.md)

## Lesson 01

[Questions](01-Language-Modeling.md)

1. **What does an autoregressive LLM predict?** A conditional distribution over next-token IDs given the available prefix. Sequence probabilities follow by multiplying successive conditionals. Decoding chooses which continuation to produce.
2. **Why does the target shift by one position?** Each row should predict the token that follows its input prefix. An unshifted objective can reward copying the visible token. A right shift in labels or slicing logits and labels must preserve the intended alignment.
3. **How can you debug unusually low training loss?** Inspect an indexed input/target pair and verify the scored token count. With evaluation mode and dropout disabled, change a token strictly after a chosen row and check that the row's logits stay the same within numerical tolerance. A change suggests future information can reach that row.
4. **Why use log-probabilities for long sequences?** Products of many small numbers can underflow. Log-probabilities add, which also gives a convenient decomposition into per-token errors.
5. **Why can a fluent factual error receive high probability?** The objective rewards likely continuations under the learned distribution. A next-token probability measures plausibility under that model and prefix. Factual verification requires evidence about the claim.

## Lesson 02

[Questions](02-Tokenization.md)

1. Token count depends on the exact bytes, normalization, regex boundaries and merge ranks. Compare normalized text, pieces and IDs against the checkpoint's vocabulary, special IDs and template. Equal vocabulary sizes do not imply matching rows.

## Lesson 03

[Questions](03-Embedding.md)

1. A one-hot row times the embedding matrix selects one row. Gather avoids materializing the one-hot vector. Tying makes one parameter receive both input lookup and output classification gradients and removes the second copy of the weights.

## Lesson 04

[Questions](04-Neural-Networks.md)

1. Affine composition stays affine; a nonlinear activation gives input-dependent behavior. Use a non-symmetric matrix and hand-computed expected output, or test with different input and output widths.

## Lesson 05

[Questions](05-Self-Attention.md)

1. Under the independent unit-variance model, scaling prevents score variance from increasing linearly with width. Perturb only the last value vector. Earlier outputs must stay fixed; verify the output shape and that the final row can change.

## Lesson 06

[Questions](06-Multi-Head-Attention.md)

1. The cache scales with KV heads, while attention weights still have one row per query position per query head. Efficient kernels can reuse K/V reads across that head group.

## Lesson 07

[Questions](07-Transformer-Block.md)

1. Pre-norm normalizes before a branch, leaving an identity path around it. Post-norm normalizes the residual sum. Log per-layer RMS and maxima for the residual and each branch, then identify the first sharp change and check precision and scaling there.

## Lesson 08

[Questions](08-Positional-Encoding-RoPE.md)

1. Rotations compose by their angle difference inside the dot product. In decode, a position counter reset to zero applies inconsistent phases relative to existing keys. Compare chunked and full logits to expose the bug.

## Lesson 09

[Questions](09-Modern-LLM-Architecture.md)

1. Establish a representative held-out workload and compare quality against latency, cost and memory bounds. Control task data and output constraints, disclose prompt templates and reasoning budgets, and count retries and timeouts. Active parameter counts alone omit memory traffic and communication.

## Lesson 10

[Questions](10-LM-Head-Softmax.md)

1. The fused loss computes stable log-softmax. Passing probabilities applies a second normalization as though they were logits. Temperature changes probability mass and can change the size of the top-p set even when ranking stays fixed.

## Lesson 11

[Questions](11-Training-Alignment.md)

1. Use SFT with target demonstrations and preference tuning when relative judgments are available. Print aligned IDs, masks and scored counts, test future-token invariance, and evaluate a deduplicated held-out set with the same scoring definition.

## Lesson 12

[Questions](12-Inference-KV-Cache.md)

1. Smaller state admits more live requests, while TTFT also depends on queueing, prefill and kernel efficiency. Check whether constraints reached the sampler, whether EOS was masked correctly, the stop reason, and whether transport or budget truncated a valid prefix.

## Lesson 13

[Questions](13-Implementation-Experiments.md)

1. Confirm identical inputs, model state and device synchronization. Profile allocation, concatenation and kernel launch overhead separately from attention, then sweep context and batch sizes with warm runs. Report end-to-end and component times.

## Lesson 14

[Questions](14-Technical-Interview.md)

1. Segment by context, concurrency and decode batch size. Check KV bytes, page allocation and eviction, memory bandwidth and decode scheduling. Compare against the prior version on the same workload. If an agreed latency or quality gate fails and the regression follows the rollout, revert while retaining traces for diagnosis.

2. Q is [B,H_q,T,d/H_q] and compact K/V are [B,H_kv,T,d/H_q]. Each query head has [T,T] weights, so explicit weights grow quadratically. Concatenated output is [B,T,d].
3. Verify shape and values against a hand-computed two-token example; perturb the final value and assert the first row stays unchanged; stress large logits and confirm finite normalized weights.
4. Use the stop reason and parser accepting state to flag truncation. Reject malformed complete outputs, then apply schema and domain constraints separately.
