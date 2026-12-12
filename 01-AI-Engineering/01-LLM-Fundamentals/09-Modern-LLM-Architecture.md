# Lesson 09 — Modern LLM Architecture

[English](09-Modern-LLM-Architecture.md) | [简体中文](09-Modern-LLM-Architecture.CN.md)

[Index](README.md) · [← 08](08-Positional-Encoding-RoPE.md) · [10 →](10-LM-Head-Softmax.md)

## Overview

Lessons 01–08 built the components of a decoder. Now we compare how complete model architectures arrange them, how parameter counts relate to actual computation, and how an application engineer chooses a checkpoint. We distinguish architectural choices from training objectives and serving policies.

## Why learn this?

A retrieval encoder, a generative assistant, and a vision-language model solve different problems. Selecting solely by parameter count or a public benchmark can waste money and degrade task reliability. Reading a configuration lets you estimate memory, identify the correct tokenizer and understand a model's capabilities and limitations.

## Learning objectives and lesson outline

1. Compare encoder-only, decoder-only and encoder-decoder models through actual input/output paths.
2. Trace a complete modern decoder and calculate its parameter budget.
3. Explain dense and mixture-of-experts (MoE) models and work through routing.
4. Understand quantization, reasoning budgets and multimodal interfaces.
5. Design a fair model-selection experiment under quality, latency and cost constraints.

## Part 1 — Three families of Transformer

An encoder converts a sequence into contextual vectors. With bidirectional attention, each valid position can attend to both preceding and following positions. BERT is an example; masked language modeling trains it to predict masked tokens from surrounding context. A classification head can use a pooled representation; a retrieval encoder can map text into a vector. Not every encoder is trained for retrieval.

A decoder-only model instead uses causal self-attention. A prompt and previously generated tokens form one sequence. Its output head predicts the next token. GPT-style and Llama-style models follow this family. A decoder can perform classification by producing labels, but its native generation objective differs from an encoder's.

An encoder-decoder model processes the source sequence with an encoder, then generates target tokens with a causal decoder. Cross-attention reads the encoder's hidden states: queries come from the target, keys and values from the source. T5 is an example. This is convenient for conditional sequence tasks such as translation, but has a different memory and computation path from putting source and target into one causal sequence.

| Family | Attention pattern | Typical output |
| --- | --- | --- |
| Encoder-only | Bidirectional self-attention | Contextual states, task head |
| Decoder-only | Causal self-attention | Next-token logits |
| Encoder-decoder | Encoder self-attention, decoder causal self-attention and cross-attention | Target-token logits |

For a translation example with five source tokens and three target input tokens, encoder self-attention has a $`5\times5`$ score matrix per head, decoder self-attention a $`3\times3`$ matrix, and cross-attention a $`3\times5`$ matrix. A decoder-only version can concatenate source and target with separators; target positions can read source and earlier target positions but source states cannot read the future. This is a structural difference, not a universal quality ranking.

## Part 2 — Read a modern decoder configuration

Consider a hypothetical Llama-style architecture, not a named checkpoint: vocabulary 32,000, width 4096, 32 layers, 32 query heads, 8 KV heads, head width 128 and gated intermediate width 11008. Assume two RMSNorm scales per layer, one final norm, no biases and full-width rotary attention. The input path is:

```mermaid
flowchart TD
  I["Token IDs: B,T"] --> E["Embedding: B,T,d"]
  E --> D["Repeat L pre-norm decoder blocks"]
  D --> N["Final RMSNorm"]
  N --> H["LM head: B,T,V"]
  H --> S["Select next token"]
```

Each block follows Lesson 07; rotary positions modify the projected queries and keys (Lesson 08). The query projection emits width d, whereas each key/value projection emits $`H_{kv}`$ times head width. Model families such as Llama and Qwen include variants with different vocabulary, layer counts, head counts, expert configurations and weight tying. Read the actual config and implementation rather than assuming every version uses identical settings.

For this example, with V vocabulary size, d width, m FFN width, L layer count, $`H_{kv}`$ KV heads and $`d_h`$ head width:

```math
\begin{aligned}
N_{\mathrm{emb}}&=Vd=131{,}072{,}000,\\
N_{\mathrm{attn}}&=2d^2+2dH_{kv}d_h=41{,}943{,}040,\\
N_{\mathrm{ffn}}&=3dm=135{,}266{,}304,\\
N_{\mathrm{block}}&=N_{\mathrm{attn}}+N_{\mathrm{ffn}}+2d\\
&=177{,}217{,}536.
\end{aligned}
```

The two RMSNorm scale vectors contribute 8192 parameters per block. RoPE in this design uses fixed frequencies, not a learned position table. If the output head shares input weights, the total is

```math
N_{\mathrm{tied}}=Vd+LN_{\mathrm{block}}+d=5{,}802{,}037{,}248.
```

An untied head adds another $`Vd`$, yielding 5,933,109,248 parameters. At two bytes per parameter, the tied model's weight payload alone is about 10.81 GiB; it excludes cache, activations and allocator overhead. Do not confuse the vocabulary size with model width, or count tied storage twice.

## Part 3 — Dense versus mixture-of-experts

A dense FFN applies the same parameterized function to each token. An MoE layer instead contains E expert networks and a router that scores experts for each token. For a simple top-k variant, the router is a linear projection from the hidden row x to E logits:

```math
r=xW_r,\qquad W_r\in\mathbb{R}^{d\times E}.
```

Choose the top-k expert indices S, then normalize their selected scores (one common routing convention):

```math
w_i=\frac{e^{r_i}}{\sum_{j\in S}e^{r_j}},\quad
y=\sum_{i\in S}w_iF_i(x).
```

Example: router logits [2,1,0,-1], k=2. Experts 0 and 1 are selected. Their normalized weights are approximately .731059 and .268941. Suppose their outputs are [2,0] and [0,4]:

```math
y\approx0.731059[2,0]+0.268941[0,4]=[1.462118,1.075766].
```

With eight experts of 100 million parameters and 200 million shared parameters, the simplified model has one billion total parameters. With two selected experts per token, its nominal active parameters are 400 million (ignoring router parameters in this toy budget). The hardware must still store or access all experts. A batch may activate every expert even though each token uses only two.

Load imbalance occurs when many tokens select the same expert. Some training methods use auxiliary load-balancing losses; capacity and dispatch policies differ. Expert parallelism distributes experts across devices, which can require all-to-all communication and introduce tail latency. MoE is not automatically cheaper or faster than every dense model. Compare memory, throughput, quality and routing behavior.

## Part 4 — Quantization, reasoning and multimodal models

Quantization represents numerical values with lower precision. For a simple symmetric integer quantizer, choose a positive scale s, round x/s, clip to the supported integer range, and approximately reconstruct x:

```math
q=\operatorname{clip}(\operatorname{round}(x/s),q_{\min},q_{\max}),\qquad \hat x=sq.
```

For s=0.1 and x=0.34, q=3 and reconstructed x=0.3. Error is -0.04. Actual weight quantization often uses groups, scales and sometimes zero points, with kernels that dequantize or compute directly. A 6-billion-parameter FP16 weight payload is 12 GB; an ideal packed four-bit payload is 3 GB before scales, metadata and unquantized layers. Lower precision is not automatically faster: hardware support and memory bandwidth matter. KV-cache precision is a separate choice.

Reasoning-oriented checkpoints may be trained to produce longer intermediate computation or use more inference-time tokens. Test-time compute also includes multiple samples, verification or search. More compute can improve some tasks but cost latency and money, and can still fail. A reasoning budget is a serving control when supported, not a guarantee of correctness. Do not equate internal reasoning length with factual accuracy.

A vision-language model commonly encodes image patches or other visual features, projects them into a compatible representation and combines them with text through shared attention or cross-attention. For a toy 224×224 image with nonoverlapping 16×16 patches, there are $`14\times14=196`$ patches before any additional tokens or compression. Real visual token counts depend on architecture and preprocessing. Document screenshots, charts and OCR tasks can benefit from vision, but text-only extraction may be cheaper and easier to validate. Evaluate visual quality, modality-specific cost and privacy constraints.

## Part 5 — Model selection is an experiment

Suppose a cheap model costs one unit per attempt and 20% of requests escalate to a model costing five additional units. The expected cost per incoming request is

```math
\mathbb{E}[C]=1+0.2(5)=2.
```

This does not measure quality. If 100 requests cost 200 units and 90 succeed, the cost per success is 200/90≈2.22. Count failed attempts, retries and routing overhead. Compare a cheap-only baseline, a strong-only baseline and a router on the same held-out tasks. Fix allowed tools, data, output contracts and budget definitions; record prompt formatting, checkpoint versions, generation settings and reasoning budgets.

Use externally checkable criteria when possible: exact extracted fields, schema validity, evidence support, executable tests or human-labeled outcomes. Report success by task category, p50/p95 latency, timeouts and cost. A paired comparison and uncertainty estimate are more informative than a single leaderboard score. Do not choose a model based only on fluent prose or public benchmarks unrelated to your workload.

## Integrated practice

Read TinyLM in fundamentals.py and trace its embedding, blocks, final norm and tied head. Calculate its unique trainable parameter count using the actual configuration and compare with sum(p.numel() for p in model.parameters()). Then inspect the pinned Llama attention and decoder source from earlier lessons, and the Mixtral paper for routing and expert dispatch. Explain which parts of the hypothetical budget apply and which do not. Design a 30-task model-selection experiment with extraction, reasoning and retrieval categories, but do not claim results until run.

## Engineering practice

Select checkpoints by held-out task success, p95 latency, context behavior, structured-output reliability and cost per successful request. Reasoning-oriented checkpoints can spend more inference tokens; benchmark several reasoning budgets with externally verifiable answers and record truncation. Quantization trades quality and hardware support for lower storage or bandwidth, with separate choices for weights and KV. Trace the dense path in TinyLM, then compare it to Mixtral's router and per-expert dispatch.

Trace `TinyLM` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## Summary

Encoder, decoder and encoder-decoder models differ in visibility and output pathways. Modern decoder configurations expose the parameters needed to estimate model weights and attention state. MoE separates total from nominal active parameters. Quantization, reasoning compute and multimodality introduce quality/cost trade-offs. Model choice requires representative measurements rather than architecture labels alone.

## Knowledge checks

1. Derive source, target and cross-attention score shapes for lengths 7 and 4.
2. Recalculate the example decoder budget with 4 KV heads and an untied head.
3. Explain why total MoE weight storage differs from per-token active parameters.
4. Compare routing strategies if the cheap model fails on a specific task category.
5. Explain why a 4-bit model may be slower than an FP16 model on some hardware.

## Interview questions

1. How would you choose between a smaller dense model and a larger reasoning or MoE model? What would invalidate a comparison?

[Answer key](Interview-Answers.md#lesson-09)

## Primary references

- [Llama 3 report](https://arxiv.org/abs/2407.21783)
- [T5](https://arxiv.org/abs/1910.10683)
- [Mixtral](https://arxiv.org/abs/2401.04088)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [QLoRA](https://arxiv.org/abs/2305.14314)
