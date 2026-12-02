# Lesson 14 — LLM Technical Interview

[English](14-Technical-Interview.md) | [简体中文](14-Technical-Interview.CN.md)

[Index](README.md) · [← 13](13-Implementation-Experiments.md)

## Mechanism

Use a timed mock interview: 10 minutes to derive the model path and shapes, 15 minutes to implement causal attention, 10 minutes to diagnose cached decode, and 10 minutes to choose a serving design. Explain in English. State assumptions first, use a sanity check on a minimal example, and name the measurement that could overturn each decision.

## Math and worked example

Case: serving has 24 GiB free after model weights. At 512 MiB of KV payload per sequence, the arithmetic ceiling is 48 simultaneous sequences. For p95 prompts twice as long the per-sequence payload doubles and the ceiling falls to 24. Runtime workspaces, fragmentation, generation growth and scheduler targets lower practical admission limits. Show the analogous calculation after halving KV heads.

## Engineering practice

Practice debugging with the tested model. Change the decode offset to zero in a scratch copy, identify the first failing parity assertion, and describe a mitigation and regression test. Then design a model comparison with a fixed held-out task mix, a latency target, valid outputs and cost per success. Score each answer 0–2 for mechanism, math and shapes, implementation and validation, engineering trade-offs, and clear English. Repeat missed sections with fresh numbers.

Trace `TinyLM and causal_attention` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_logits_causality_and_tying
```

## Interview questions

1. A rollout shows normal TTFT but rising p95 inter-token latency on long contexts. How do you investigate? When would you roll back?
2. Trace the shapes for input [B,T,d], H_q query heads and H_kv KV heads. Identify tensors that grow quadratically with T.
3. Implement naive causal attention. Design three tests for shapes, masks and numerical stability.
4. A structured output is cut off at the budget. How would the serving stack distinguish malformed syntax, truncation and an invalid field value?

[Answer key](Interview-Answers.md#lesson-14)

## Primary references

- [Transformer paper](https://arxiv.org/abs/1706.03762)
- [GQA paper](https://arxiv.org/abs/2305.13245)
- [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180)
