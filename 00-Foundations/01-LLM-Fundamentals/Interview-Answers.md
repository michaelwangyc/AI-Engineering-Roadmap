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

## Expanded workbook

### 1. Language modeling

**Q01.** Multiply successive conditionals to get .01; NLL = -ln(.01) ≈ 4.60517. Logs turn products into sums and avoid underflow.

**Q02.** MLE .75,.25,0; add-one 4/7,2/7,1/7. An unseen target otherwise has infinite NLL.

**Q03.** NLL=-ln(.125)/2≈1.039721; PPL≈2.828427. Average over scored tokens.

### 2. Tokenization

**Q04.** Words need large vocabularies and can be unknown; characters/bytes cover more inputs at longer lengths. Subwords reuse common pieces.

**Q05.** (97,98) count 4, reverse 2; merge into 256, then merge (256,256) into 257. ababab → [257,256].

**Q06.** Compare model/tokenizer revisions, bytes, normalization, pre-tokenization, vocab mapping, merge ranks, special IDs and chat template; locate first divergence.

### 3. Embeddings

**Q07.** Table [50000,768], output [4,10,768], 38.4M parameters and 76.8 MB decimal.

**Q08.** One-hot row selects a table row. Repeated IDs scatter-add gradients: [1,2]+[3,-1]=[4,1]. Output tying can add another gradient path.

**Q09.** Token vectors are optimized in a language model; contextual hidden states incorporate context; retrieval embeddings are pooled and trained/evaluated for retrieval similarity.

### 4. Neural networks

**Q10.** (xW1+b1)W2+b2=x(W1W2)+(b1W2+b2). Nonlinearity breaks this equivalence.

**Q11.** y=7,L=2, dL/dy=2,dL/dw=4,dL/db=2; with eta=.1, w'=2.6,b'=.8.

**Q12.** Shared matrices act independently on each row; perturbing one position changes only that output row. Attention is the cross-position operation.

### 5. Self-attention

**Q13.** Q/K [6,64], V [6,32], scores [6,6], result [6,32]. A later projection may restore width 512.

**Q14.** Each product has variance 1; sum of d_k independent products has variance d_k. Scaling by sqrt(d_k) restores variance 1; this is not a universal learned-distribution assumption.

**Q15.** First output 10. Second scores [2,4], weights ≈[.119203,.880797], output ≈18.807971.

**Q16.** Perturb future K/V or IDs and check earlier outputs; use large finite logits and verify finite normalized rows and zero forbidden weights. Define fully masked row behavior.

### 6. Multi-head attention

**Q17.** Head width 64, projection widths 1024/256/256. Q [B,16,T,64], KV [B,4,T,64]. Group size 4; floor(13/4)=3.

**Q18.** 2×1024²+2×1024×4×64=2,621,440. Full MHA has 4,194,304. Query distributions still number 16.

**Q19.** Use unique sentinel values for time and head indices, transpose [B,H,T,d_h] to [B,T,H,d_h] before reshape, and compare manual concatenation.

### 7. Transformer blocks

**Q20.** LN=[1,-1] (mean 1, variance 1); RMSNorm=[sqrt(2),0] (RMS sqrt(2)). RMSNorm does not center.

**Q21.** For y=x+F(x), J=I+J_F. Pre-norm preserves identity outside norm; post-norm multiplies by normalization Jacobian. Residuals help but do not guarantee stable gradients.

**Q22.** 2dm=3,145,728 versus 3dm=4,718,592 without biases; gating multiplies two projected vectors elementwise.

### 8. Positions and RoPE

**Q23.** With row permutation P, Q/K/V become PQ/PK/PV, scores PSPᵀ and output PO. A fixed causal mask breaks arbitrary permutation equivariance.

**Q24.** Rotations compose and transpose inverts them, so R_pᵀR_q=R_(q-p). The positional score depends on difference for fixed content; earlier layers may change the content.

**Q25.** Compare full logits with chunked logits at matching positions; old keys are already rotated; use correct absolute offsets for new Q/K and avoid re-rotating old keys.

### 9. Modern architectures

**Q26.** Encoder can read bidirectionally; decoder causal self-attends; encoder-decoder also cross-attends from target queries to source keys/values. Evaluate task-specific training.

**Q27.** Ignoring router: total 1B, nominal active 400M. All experts must remain accessible and a batch may activate all experts.

**Q28.** Check actual kernel support, dequantization, device placement, bandwidth, batch/context and precision fallback. Measure prefill/decode and quality separately.

### 10. Output and decoding

**Q29.** L=logsumexp(z)-z_y; gradient of logsumexp is softmax, so gradient=p-one_hot(y).

**Q30.** Subtract 1000; probabilities ≈[.422319,.422319,.155362]. Loss ≈1.861995.

**Q31.** Top-k [.625,.375,0,0]; top-p [.526316,.315789,.157895,0] because first three have mass .95.

**Q32.** Grammar and schema constrain syntax/types; external domain checks, authorization and side-effect controls are still necessary. Detect incomplete output with parser state and stop reason.

### 11. Training and alignment

**Q33.** Teacher forcing provides true prefixes; attention controls visibility; loss mask selects scored targets. Prompt may be visible but unscored.

**Q34.** (8+9)/(5+15)=.85; not the unweighted mean of 1.6 and .6.

**Q35.** SFT uses demonstrations; DPO fixed preference pairs/reference; reward-model RL uses sampled responses/rewards; original GRPO uses group-relative reward signals without separate critic. Choose based on data, verifier and failures.

**Q36.** Margin -1; loss softplus(.5)≈.974077; derivative -.5 sigmoid(.5)≈-.311230. Descent increases margin, not necessarily absolute chosen likelihood.

**Q37.** 16(4096+1024)=81,920 versus dense 4,194,304. QLoRA quantizes frozen base; adapter, activations and optimizer memory remain.

### 12. Inference and serving

**Q38.** Prefill consumes four and selects first; next forward consumes first and selects second. Cache has five positions; second is not yet consumed.

**Q39.** 2×24×4×128×8192×2=402,653,184 bytes=384 MiB, excluding overhead.

**Q40.** Old projections are reused, but new queries still score allowed keys and read values. Dense per-step attention changes quadratic full-prefix to linear single-query work.

**Q41.** Iteration scheduling interleaves requests; prefix reuses compatible state; paging manages KV allocation; FlashAttention reduces dense intermediate traffic; speculative decoding verifies draft proposals.

**Q42.** TTFT100; ITLs25/30/35; TPOT30; E2E200 ms. Throughput needs total tokens over a wall-clock window.

### 13. Implementation and debugging

**Q43.** Check split leakage, tokenizer fit, labels/masks, baseline and held-out curves; repeated-sequence fitting verifies training plumbing, not generalization.

**Q44.** Check absolute offsets, rectangular causal mask, cache length/head order; compare layer/token logits and one-token/chunk cases at fixed weights and dtype.

**Q45.** Target hardware, representative lengths/load, repeated latency distributions, fixed quality and config, synchronization, memory, queueing and timeouts; separate microbenchmark from service metrics.

### Integrated-case reasoning

1. 48 sequences; doubled length 24; half KV heads at original length 96; both changes 48. These are payload ceilings only.
2. Segment by length, concurrency, batch and version. Measure queue, bandwidth, allocation/eviction, scheduler and kernels. Reproduce under matched load; roll back on predefined SLO failure attributable to rollout.
3. Cost per success 1.25 vs 2. Only second meets 88 success requirement; latency still must pass. Compare paired outcomes, uncertainty and task slices.
4. Stop reason and parser accepting state detect truncation. Validate schema/domain and separate authorization on completed output. Bounded retry; never execute partial or unauthorized calls.
