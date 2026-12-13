# I10 · Capstone and Interview Mastery

[English](I10-Capstone-and-Interview-Mastery.md) · [简体中文](I10-Capstone-and-Interview-Mastery.CN.md) · [Index](README.md) · [← I09](I09-AI-Infrastructure-Performance-Engineering.md)

## Overview and learning objective

Defend both projects under explicit constraints. Demonstrate parity first, account for memory and communication, then characterize performance on the available host. Keep a separate acceptance path for an NVIDIA GPU and for a multi-node system.

Prerequisite reading · [13-Evaluation-Project-and-Interview](../00-Foundations/04-AI-Evaluation/13-Evaluation-Project-and-Interview.md)

## Mechanism and data flow

MiniVLLM combines chunked prefill, continuous admission, a fixed KV pool and batched greedy decode. Trace one page from reservation through token append and release, including an injected exception. Its primary oracle recomputes the entire prefix with identical weights. GPU Kernel Lab combines CPU tile semantics, stable reductions, a naive and tiled CUDA GEMM, and optional Triton row operators. Its oracle is a separately computed dense product or framework reduction. Agreement on CPU validates the numerical target; the GPU implementations have their own executable parity checks.

## Derivation and worked example

```math
M_{pool}=2L\,N_{page}S\,H_{kv}d_hs
```

For the two-layer CPU model with 24 pages, 4 slots/page, two KV heads, width eight and FP32, pool payload is 24,576 bytes. Four requests with lengths/budgets (5,8),(5,8),(2,6),(1,4) require 3,3,2,1 pages at maximum, nine pages in all if simultaneously resident. The supplied benchmark admits at most three at once. Payload excludes temporary gathered tensors, weights and allocator overhead. Compute the case with page size one before proposing a memory saving: smaller pages reduce internal slack, yet table and gather overhead rise.

## Implementation walkthrough

For the defense, run the test suite, the controlled engine workload and the two-rank experiment in that order. Inspect one output mismatch before touching performance settings. In GPU Kernel Lab compare naive and tiled code at a ragged boundary. On an NVIDIA host capture device identity, driver, toolkit, compiler options, clocks, kernel shapes and event timing. On multiple nodes also record topology and rank placement.

[MiniVLLM](../06-Projects/MiniVLLM/README.md) · [GPU Kernel Lab](../06-Projects/GPU-Kernel-Lab/README.md)

From the Infra directory, after the setup described in the index, run

```bash
python -m unittest -v test_infra
```

## Engineering trade-offs and diagnosis

Run a 45-minute defense: ten minutes for Roofline and page arithmetic, fifteen to implement a masked tail or cache parity test, ten to diagnose a deliberately failed request, and ten to choose a parallel strategy under a latency budget. A passing engineering demonstration includes reproducible commands, a falsifiable prediction, a failing counterexample and a measured result with limits. Record the hardware matrix and separate open verification items before presenting any speed claim.

## Separate project evidence from projections

For the capstone, keep a ledger with the workload, mathematical invariant, oracle, measured quantities and missing hardware checks. The CPU engine's greedy parity is necessary but insensitive when two nearby logits preserve argmax, so also compare continuous logits after restoring paged K/V. The kernel project uses ragged sizes to exercise predicates that square multiples would miss. When a comparison fails, shrink shape and batch size, freeze weights and input, then find the first divergent layer or tile. Preserve the failing case as a regression before claiming a fix.

```math
|a_i-b_i|\le\mathrm{atol}+\mathrm{rtol}\,|b_i|
```

## Independent exercise and English interview

Show a failure that the CPU tests cannot exclude, and describe the smallest hardware reproduction.

Design a go/no-go review for replacing a dense reference with a fused GPU operator and switching service to paged KV in the same release.

[Separate answers](Interview-Answers.md#i10) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://arxiv.org/abs/2309.06180) · [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

## Capstone defense prompts

1. **Concept.** Distinguish sectors counted by the CPU model, transactions served by cache and physical HBM bytes.
2. **Derivation.** Derive ring sent volume for a 64 MiB gradient on four ranks and explain why that number alone cannot predict time.
3. **Implementation.** Implement a four-slot page map and append two tokens across a boundary. Construct a logit comparison sensitive to an offset error.
4. **Trade-off.** Compare page sizes one and sixteen at fixed capacity. Explain how length distribution and last-page slack affect the decision.
5. **Debugging.** The first resumed training step diverges although saved weights match. Give a verification sequence ordered by dependency.
6. **Architecture.** For long prompts and short outputs compare local and remote decode. Identify queue and data-transfer boundaries.
7. **Advanced follow-up.** Design cross-request prefix reuse with fault isolation. Explain copy-on-write for partial pages and reference counting after cancellation.

Score each dimension 0–2: zero for missing mechanism or evidence, one for correct reasoning, two for correct reasoning with an independent derivation, counterexample or executable check. Attempt the prompts before opening the [defense key](Interview-Answers.md#defense).
