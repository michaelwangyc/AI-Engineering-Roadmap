# Lesson 09 — Modern LLM Architecture

[English](09-Modern-LLM-Architecture.md) | [简体中文](09-Modern-LLM-Architecture.CN.md)

[Index](README.md) · [← 08](08-Positional-Encoding-RoPE.md) · [10 →](10-LM-Head-Softmax.md)

## Mechanism

Decoder-only models use causal self-attention over prompt and continuation. Encoders can attend bidirectionally; encoder-decoder models add cross-attention from the decoder to source representations. Llama-style decoders combine pre-RMSNorm, RoPE, GQA and gated FFNs. A mixture of experts (MoE) routes each token to a few FFNs using scores from a learned router. Routing can create imbalanced loads and cross-device traffic even when nominal active FLOPs are low.

## Math and worked example

For expert outputs E_i(x), top-k routing computes the sum of w_i E_i(x) over selected experts with weights normalized over that set in a common variant. With eight same-sized experts and k=2, one token uses two experts' FFN computation while all eight sets of weights must be available. Total and active parameter counts also include shared layers. At the application layer, if a small model costs 1 unit and 20% of requests retry on a model costing 5, expected cost is 1+0.2×5=2 units, plus any extra routing costs.

## Engineering practice

Select checkpoints by held-out task success, p95 latency, context behavior, structured-output reliability and cost per successful request. Reasoning-oriented checkpoints can spend more inference tokens; benchmark several reasoning budgets with externally verifiable answers and record truncation. Quantization trades quality and hardware support for lower storage or bandwidth, with separate choices for weights and KV. Trace the dense path in TinyLM, then compare it to Mixtral's router and per-expert dispatch.

Trace `TinyLM` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_cached_chunks_and_storage
```

## Compare under a serving budget

Consider an illustrative held-out set of 100 requests. A baseline costing 100 units with 80 successes costs 1.25 units per success. A reasoning configuration costing 180 units with 90 successes costs 2 units per success. If at least 88 successes are required, only the second meets that quality requirement in this example, and it still needs to meet the latency requirement. Report paired task outcomes, budget-exhaustion rates, and a confidence interval; a single average can hide gains on math and regressions on extraction. Reasoning budget is a serving control when the interface exposes it, whereas architectural capacity is fixed by the checkpoint.

For the source walkthrough, compare Llama's attention projection and cache update with its decoder MLP. In Mixtral, the sparse block instead computes router probabilities, selects experts, and accumulates weighted expert outputs back to token rows. Token-to-expert dispatch and interconnect matter in addition to arithmetic.

## Interview questions

1. How would you choose between a smaller dense model and a larger reasoning or MoE model? What would invalidate a comparison?

[Answer key](Interview-Answers.md#lesson-09)

## Primary references

- [Llama 3 report](https://arxiv.org/abs/2407.21783)
- [T5](https://arxiv.org/abs/1910.10683)
- [Mixtral](https://arxiv.org/abs/2401.04088)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [QLoRA](https://arxiv.org/abs/2305.14314)
