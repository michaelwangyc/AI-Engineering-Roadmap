# Lesson 08 — Positional Encoding & RoPE

[English](08-Positional-Encoding-RoPE.md) | [简体中文](08-Positional-Encoding-RoPE.CN.md)

[Index](README.md) · [← 07](07-Transformer-Block.md) · [09 →](09-Modern-LLM-Architecture.md)

## Mechanism

Learned absolute position vectors and sinusoidal vectors can be added to inputs. A causal mask imposes order through visibility. Rotary position embedding (RoPE) additionally makes query-key scores depend explicitly on position differences by rotating projected Q and K, leaving V unchanged. Each pair of channels uses a frequency, commonly base raised to minus 2j/d_h.

## Math and worked example

For rotation matrix R(pω), orthogonality gives R(pω)ᵀR(qω)=R((q−p)ω). Thus the rotated inner product depends on q−p for fixed content vectors. With both content vectors [1,0], ω=π/2, p=2 and q=3, the difference is one step and the inner product is zero; at q=4 it is −1. The norm is invariant.

## Engineering practice

The lab pairs adjacent features. The pinned Llama implementation rotates halves; changing pairing conventions requires compatible projection weights. Cached keys have already been rotated, so rotate new keys and queries at their absolute offset. A longer configured window can still degrade quality; evaluate accuracy by position and length after applying any RoPE scaling.

Trace `rope` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_rope_relative_position
```

## Interview questions

1. Why does RoPE encode relative position? Why can prefill pass while incremental decode fails?

[Answer key](Interview-Answers.md#lesson-08)

## Primary references

- [Transformer sinusoidal positions](https://arxiv.org/abs/1706.03762)
- [RoFormer](https://arxiv.org/abs/2104.09864)
- [Position interpolation](https://arxiv.org/abs/2306.15595)
