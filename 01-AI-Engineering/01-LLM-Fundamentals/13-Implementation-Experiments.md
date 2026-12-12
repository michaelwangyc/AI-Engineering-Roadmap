# Lesson 13 — Implementation & Experiments

[English](13-Implementation-Experiments.md) | [简体中文](13-Implementation-Experiments.CN.md)

[Index](README.md) · [← 12](12-Inference-KV-Cache.md) · [14 →](14-Technical-Interview.md)

## Overview

This is the capstone lab for the LLM chapter: build a small GPT-style causal language model, understand every component, train it on a controlled corpus, generate text with and without a KV cache, and produce an honest engineering report. You will reuse the tested references in this directory only after attempting the corresponding component. This is a learning model, not a pretrained foundation model.

## Why learn this?

A framework can hide an incorrect attention mask, shifted labels, a misordered head dimension or a cache offset until the system fails. Building a small model makes these errors observable. In an interview, you should be able to show not only that code ran, but why it computes the intended function, what you tested, and which performance conclusions are supported.

## Learning objectives and lesson outline

1. Establish the environment, dataset boundaries and baseline.
2. Implement tokenization, embedding, attention and the decoder block incrementally.
3. Connect the LM head, shifted loss and training loop.
4. Implement sampling and cached generation.
5. Design correctness, quality and performance experiments separately.
6. Deliver a reproducible report and defend its limitations.

## Part 1 — Environment and project contract

Use the installation commands in the Run the lab section below. The shared reference is fundamentals.py; the existing experiments and tests are independent verification aids. Create your own scratch module rather than changing the reference until your implementation passes the same invariants. Work on CPU first; GPU access is optional. Set a seed, record Python/PyTorch/NumPy versions, device, dtype, thread count and model configuration.

The model contract is input integer IDs [B,T] and output logits $`[B,T,V]`$. Use unpadded sequences, causal attention, fixed model width, pre-RMSNorm, RoPE, GQA and a tied output head. The reference TinyLM implements these choices, but does not implement a production tokenizer, sliding window, paged allocation, batching scheduler or model server.

```mermaid
flowchart TD
 A["Training text"] --> B["Fit tokenizer on training split"]
 B --> C["Encode train and held-out text"]
 C --> D["Embedding"]
 D --> E["Causal attention + FFN blocks"]
 E --> F["LM head"]
 F --> G["Shifted cross-entropy"]
 G --> H["Backprop + optimizer"]
 H --> E
 F --> I["Generation and KV-cache tests"]
```

## Part 2 — Dataset and tokenizer

Separate raw documents before fitting the tokenizer. A random token-level split of overlapping windows can leak almost identical prefixes into validation. Use the same tokenizer for both splits. The following toy corpus intentionally uses repeated grammatical patterns to make the lab inexpensive. It is not a language-understanding benchmark.

```python
from fundamentals import ByteBPE

train_docs = [
    "the cat likes milk\n", "the dog likes water\n",
    "the cat drinks water\n", "the dog drinks milk\n",
]
dev_docs = ["the cat likes water\n", "the dog drinks water\n"]
tokenizer = ByteBPE(train_docs, num_merges=12)
vocab_size = len(tokenizer.vocab)
assert tokenizer.decode(tokenizer.encode(dev_docs[0])) == dev_docs[0]
```

The tokenizer has a byte fallback. For an actual larger corpus, fit on training documents only, split by source, and use explicitly documented BOS/EOS boundaries and special IDs. The toy example uses newline text and independent document windows, not a learned EOS. Compare the original bigram.py baseline on a compatible tokenization and scoring definition before interpreting a neural-model improvement. Do not compare perplexities across different tokenizers as if they were the same measure.

## Part 3 — Build the model one component at a time

### Stage A: Embedding

Implement an embedding lookup E[ids]. If the table has V rows and d columns, then a batch of B sequences of T token IDs becomes

```math
I\in\{0,\ldots,V-1\}^{B\times T},\qquad
X=E[I]\in\mathbb{R}^{B\times T\times d}.
```

Check repeated IDs and one-hot multiplication from Lesson 03. In PyTorch, nn.Embedding manages gradients. Use a deterministic tiny table before testing random weights.

### Stage B: Causal attention

Implement a NumPy single-head reference first. Calculate QK transpose, scale, apply the lower triangular mask, subtract the row maximum, normalize, and aggregate V. Compare against causal_attention and torch.nn.functional.scaled_dot_product_attention. Do not skip the future-value perturbation test: it catches a reversed mask even when the output dimensions look correct.

Extend to multiple heads and GQA. For width $`d=32`$, four query heads and two KV heads, the head width is eight. Query tensor shape is $`[B,4,T,8]`$; compact keys and values are $`[B,2,T,8]`$. Expand or group them consistently. After attention, transpose back to $`[B,T,4,8]`$ and merge to $`[B,T,32]`$. Apply RoPE to Q/K using positions, not to V.

### Stage C: Decoder block

Implement the two residual branches from Lesson 07. Add a zero-output-branch identity test, verify output shape and test causal independence. For a gated FFN of intermediate width m, the gate and up projections expand to m and the down projection returns to d.

```math
X_1=X+\operatorname{Attn}(\operatorname{RMSNorm}(X)),
\qquad
X_2=X_1+\operatorname{FFN}(\operatorname{RMSNorm}(X_1)).
```

Stack two blocks with nn.ModuleList, final RMSNorm and LM head. Tie the output weight to the embedding weight (one parameter object) and check the output vocabulary shape. These steps map to Attention, Block and TinyLM in fundamentals.py. Use them as comparison implementations, not as proof your own implementation is correct.

## Part 4 — Train the model, then measure held-out loss

For a fixed window of length $`T+1`$, the first T tokens are inputs and the last T are labels, shifted by one. The loss is mean negative log probability of the true label. The following integration example builds windows of equal length without crossing document boundaries. The toy validation documents are held out before tokenizer fitting; they are deliberately similar to training and cannot measure broad generalization.

```python
import math
import torch
from fundamentals import TinyLM, next_token_loss

torch.manual_seed(7)
torch.set_num_threads(1)

def windows(docs, length=4):
    rows = []
    for doc in docs:
        ids = tokenizer.encode(doc)
        rows.extend(ids[i:i+length+1]
                    for i in range(len(ids)-length))
    if not rows:
        raise ValueError("No windows: reduce length or merge count")
    return torch.tensor(rows, dtype=torch.long)

train = windows(train_docs)
dev = windows(dev_docs)
model = TinyLM(vocab=vocab_size, width=32,
               query_heads=4, kv_heads=2, layers=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

def evaluate(data):
    model.eval()
    with torch.no_grad():
        loss = next_token_loss(model, data).item()
    return loss, math.exp(loss)

before = evaluate(dev)
for step in range(80):
    model.train()
    optimizer.zero_grad()
    loss = next_token_loss(model, train)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if (step + 1) % 20 == 0:
        print(step + 1, loss.item(), evaluate(dev))
print("dev before:", before, "dev after:", evaluate(dev))
```

Combine this snippet with the tokenizer snippet above in one script. The printed values will depend on environment and random initialization; no result is assumed. The training set contains overlapping windows, but none are constructed across the train/dev boundary. For a serious experiment, use a larger independent corpus, larger context, token-weighted held-out loss, multiple seeds and a final test split untouched during tuning.

## Part 5 — Implement generation

Generation should consume the prompt once, choose the next token, then consume that token at the next step. Inference runs in eval mode without gradient recording. The following fixed-length generator deliberately has no EOS logic because the toy tokenizer has no special EOS ID. A production service must implement model-specific stopping conditions. Untrained or partially trained byte models may generate invalid UTF-8, so inspect IDs and decode bytes with explicit error handling.

```python
@torch.inference_mode()
def generate(model, prompt_ids, steps=8, use_cache=True):
    if not prompt_ids or steps < 0:
        raise ValueError("Nonempty prompt and nonnegative steps required")
    model.eval()
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    if steps == 0:
        return ids[0].tolist()
    logits, cache = model(ids)
    for i in range(steps):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if i + 1 == steps:
            break
        if use_cache:
            logits, cache = model(nxt, past=cache)
        else:
            logits, cache = model(ids)
    return ids[0].tolist()

prompt = tokenizer.encode("the cat ")
cached = generate(model, prompt, use_cache=True)
full = generate(model, prompt, use_cache=False)
# Greedy sequences usually agree; near-tied logits can differ
# by floating-point rounding. Logit parity is the stronger test.
print("cached IDs:", cached, "full IDs:", full)
raw = b"".join(tokenizer.vocab[i] for i in cached)
print(raw.decode("utf-8", errors="replace"))
```

Next implement temperature and top-p from Lesson 10. For stochastic comparison use identical random draws or compare probability distributions; independently sampled strings are not a correctness test. The cache invariant compares logits at corresponding positions using the same weights and inputs.

## Part 6 — Experiments: three separate questions

**Correctness:** Does the implementation match its mathematical contract? Run the shared tests, then add tests for your own implementation. Verify tokenizer round trip, embedding lookup, attention shape/mask, RoPE relative offset, weight tying, shifted loss, nonzero gradients, and full-vs-cached logits. For parity use absolute and relative tolerances chosen for dtype, and record the first mismatching position.

**Quality:** Did training improve prediction on independent examples? Track held-out NLL and perplexity on a fixed tokenization. Compare bigram and neural models where scoring is comparable. Do not claim that lower training loss or one attractive generated sentence proves generalization. Plot train/dev curves and inspect failure examples.

**Performance:** Did caching reduce repeated computation and wall-clock time in this setup? The existing experiments.py uses a 32-token prefill and 64 replay steps, with a fixed sequence. Projection positions per layer are

```math
N_{\mathrm{cached}}=32+64=96,\qquad
N_{\mathrm{full}}=32+\sum_{t=33}^{96}t=4160.
```

For two layers, one batch, two KV heads, head width 8, 96 cached positions and float32:

```math
M=2(1)(2)(96)(2)(8)(4)=24{,}576\ \text{bytes}.
```

Use one-factor sweeps (context length, KV heads, dtype if supported) and report warmup, repetitions, median and spread. Keep the same model and IDs for cached/uncached comparisons. A CPU concatenation-based cache can be slower at short lengths; measure rather than assume. Do not interpret this as a production GPU throughput benchmark.

| Experiment | Controlled variables | Output evidence |
| --- | --- | --- |
| Full vs cached | Weights, IDs, dtype | Maximum logit error, first mismatch |
| Context sweep | Model, batch, device | Median and p95 loop latency, payload |
| KV head sweep | Width, layers, token count | Payload vs formula; within-model parity |
| Training | Train/dev split, tokenizer, seeds | Held-out loss, PPL, failure analysis |

## Part 7 — Deliverables and acceptance

Deliver your own implementation, a small dataset specification, runnable commands, unit tests, a benchmark table with actual results, and a short report explaining architecture choices. Include a failure you investigated and the invariant that detected it. Report unrun experiments as unrun. Historical measurements below are from the earlier lab revision and are not a fresh run of the new teaching examples.

Completion gates: explain every shape without notes; reproduce the two-token attention example; pass causal and cache parity tests; distinguish training loss from held-out evidence; calculate memory; explain a performance regression without guessing. Then do the English project defense in Lesson 14. This chapter project is preparation for the later AgentForge capstone, not a substitute for it.

## Engineering practice

Run the tests and experiment below before modifying anything. Next vary one factor such as sequence length or KV heads, repeat with new seeds, and report latency distributions with the environment. The lab has no padding, allocator paging, real service queue or distributed execution. It uses concatenation for cache growth, which copies prior state. CPU medians measure the replay loop and do not estimate GPU serving tail latency or deployment throughput.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

### Run the lab

Run from this chapter directory with Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python experiments.py
```

### Observed results

All 14 tests passed, including the five existing bigram tests. Each path was timed eight times per KV-head count. The output reports medians.

```text
Darwin arm64, torch=2.15.0, numpy=2.5.5
'banana banana': bytes=13, tokens=1
'中文 banana': bytes=13, tokens=8
KV heads=1: bytes=12288, max_abs=7.63e-06, prefix_recompute_ms=29.71, cached_ms=15.99
KV heads=2: bytes=24576, max_abs=7.63e-06, prefix_recompute_ms=29.85, cached_ms=15.89
KV heads=4: bytes=49152, max_abs=7.63e-06, prefix_recompute_ms=29.68, cached_ms=15.79
Repeated-sequence training loss: 38.7890 -> 0.0001
```

One tokenizer example is in the training corpus, so the token counts illustrate corpus dependence. Training loss is on the same repeated sequence and measures optimization plumbing. Cache timings describe this CPU setup and model. The payload formula explains the change across KV-head counts.

## Verified example run

The Lesson 10–13 teaching examples were executed in a local Linux CPU environment, PyTorch 2.10.0+cpu, NumPy 2.3.5, one thread. The local fundamentals.py Git blob SHA matched the remote reference (1f9d7b76a59903a7004c218522e778a811f4de74). Because direct GitHub cloning was unavailable in the environment, the teaching snippets were copied into a local verification script. The complete repository test suite and GPU benchmarks were not rerun in this revision.

| Check | Observed in this run |
| --- | --- |
| Lesson 10: top-p=.9 | Frequencies [0.737,0.263,0] over 10,000 draws; third candidate excluded |
| Lesson 11: DPO loss | 0.474076986; chosen-score gradient -0.188770339 |
| Lesson 12: full vs chunked logits | Max absolute error 7.62939453125e-6; parity assertion passed; KV payload 1280 bytes |
| Lesson 13: data windows | Train [30,5], dev [15,5] |
| Lesson 13: cached vs full greedy generation | Identical IDs in this run |

| Training step | Train NLL (before update) | Dev NLL (after update) | Dev PPL |
| ---: | ---: | ---: | ---: |
| 0 | — | 29.758137 | 8.39063e12 |
| 20 | 1.590455 | 1.530395 | 4.620002 |
| 40 | 0.225182 | 0.259692 | 1.296531 |
| 60 | 0.210582 | 0.284627 | 1.329266 |
| 80 | 0.208868 | 0.298326 | 1.347600 |

In this tiny corpus run, training loss continued to fall while validation loss increased after step 40. This is a signal to investigate overfitting, not a broad generalization result. High initial NLL may reflect random initialization and the scale of tied output logits. One run does not replace multiple seeds, an untouched test set and baseline comparison. Interpret historical timing measurements separately from this functional check.

## Summary

A Mini GPT combines tokenizer, embedding, causal attention, decoder blocks and LM head. Shifted cross-entropy and backpropagation train it; sampling and KV reuse generate output. Correctness, quality and speed require different evidence. A reproducible small experiment is more valuable than an unsupported production-scale claim.

## Knowledge checks

1. Why fit the tokenizer on training data only?
2. What should happen if future token IDs are perturbed?
3. Why can a full-vs-cached test pass even if the model has never trained?
4. Why can training loss approach zero while validation loss stays high?
5. What additional evidence would be required before claiming production serving speedup?

## Interview questions

1. Your cache benchmark is slower than the reference on short prompts. What would you examine before redesigning it?

[Answer key](Interview-Answers.md#lesson-13)

## Primary references

- [PyTorch testing documentation](https://docs.pytorch.org/docs/stable/testing.html)
- [PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
