# Week 01 — LLM systems introduction and GPU programming

LLM 系统概述与 GPU 编程 · 08/24–08/28, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 8/24 — LLM systems introduction

**Detailed lecture notes:** [Lecture 01 — Introduction to LLM (中文详细笔记)](Lecture-01-Notes.md)

Model execution is a chain from tokenization to embedding, repeated Transformer blocks, output projection and token selection. Training additionally saves or recomputes activations, propagates gradients and updates weights. The hardware challenge is that compute, memory capacity, memory bandwidth and communication all impose different limits.

For a dense model with P parameters stored at b bytes each, weights alone occupy Pb bytes. A 7B FP16 model therefore needs about 14 GB (decimal), before KV cache and runtime buffers. A first-order training cost estimate for a dense decoder is roughly 6PT FLOPs for T training tokens, assuming dense matrix multiply dominates; attention and other overhead alter that estimate.

### 8/26 — GPU programming
A CUDA grid contains blocks, blocks contain threads, and threads are typically scheduled in groups of 32 (warps on NVIDIA). A kernel is executed by many threads. Index a 1-D element using i = blockIdx.x * blockDim.x + threadIdx.x; guard i < n. GPU throughput benefits from parallel work and contiguous memory access, but occupancy does not by itself guarantee performance.

### 8/28 — Recitation 1
Set up the CUDA environment and run a simple kernel. Compile, check runtime errors, synchronize before timing, compare against a CPU reference, and distinguish host-device copies from kernel time.

**Study check:** calculate model weight memory for FP16 and INT8; write and test vector addition for n not divisible by the block size.

## Assigned reading
- Programming Massively Parallel Processors, 4th ed., chapters 2–4 (official syllabus)

## Official milestone
HW1 setup

