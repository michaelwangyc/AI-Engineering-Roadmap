# AI Infrastructure Engineering · Course design

[English](Course.md) · [简体中文](Course.CN.md) · [Index](README.md) · [Studio / 样课](studio/Lesson.md)

A token service misses its deadline after a batch change. Track one request from tensor storage through kernels and queues to a costed capacity decision. You will maintain GPU Kernel Lab and MiniVLLM in parallel.

**Scope** 51 planned lessons in 10 modules. One worked studio is available below. Existing chapter pages are background readings. The remaining lesson specifications are teaching plans.

## Placement and pacing

Read F03 §15 and compute traffic for a matrix multiply. From F01 explain one cached decode step. Use F04 to define a percentile and a sampling unit. If stuck, revisit just that step before I01.

[F01](../00-Foundations/01-LLM-Fundamentals/README.md) · [F02](../00-Foundations/02-ML-DL-Fundamentals/README.md) · [F03](../00-Foundations/03-Computer-Systems/README.md) · [F04](../00-Foundations/04-AI-Evaluation/README.md)

Suggested weeks · 1–3 · I01–I02 → 4–7 · I03–I04 → 8–10 · I05 → 11–14 · I06–I08 → 15–16 · I09–I10

Allow eight hours a week. Start each week by reproducing a failure. Spend two hours on derivations and source reading, three building a minimal version, two comparing against a baseline and one defending results. Keep a prediction log before opening the reference solution.

After I04 defend an operator under a new shape. After I05 compare paged and full-prefix output. After I08 restore a failed worker on a reduced fixture. In I10 defend both projects against an unseen workload. CPU models earn modeling credit only. CUDA, Triton and multi-node NCCL remain pending until corresponding hardware runs.

## Assessment

Use 100 points across the portfolio. Derivation 20, independent implementation 25, controlled experiments 20, debugging 15, design trade-offs 10, English defense 10. A proposed pass requires 80 points, reproducible outputs and no unresolved correctness or permission violation. Partial credit requires an inspectable intermediate result. Repeat the failed task on a changed input after one week and attach the original failure.

| Module | Topic | Lessons |
|---|---|---:|
| I01 | Workload diagnosis | 4 |
| I02 | GPU execution and data movement | 4 |
| I03 | CUDA kernel construction | 5 |
| I04 | PyTorch and compiler internals | 5 |
| I05 | Building an inference engine | 8 |
| I06 | Collective communication | 5 |
| I07 | Distributed training | 6 |
| I08 | Distributed inference | 5 |
| I09 | Service capacity and regressions | 5 |
| I10 | Systems defense | 4 |

## I01 · Workload diagnosis

**I01.01**  Trace one decoder step and annotate tensor shapes

**I01.02**  count FLOPs and bytes at one memory boundary

**[I01.03](studio/Lesson.md)**  derive the Roofline crossover

**I01.04**  measure warm and cold execution

**Assessment**  Defend a batch choice under a deadline. Change the weight reuse assumption and identify which conclusion breaks.

## I02 · GPU execution and data movement

**I02.01**  Map threads to SMs, warps and SIMT lanes

**I02.02**  draw register, shared memory and HBM lifetimes

**I02.03**  count memory sectors and bound occupancy

**I02.04**  compare Tensor Core precision and PCIe, NVLink, NVSwitch paths

**Assessment**  Submit a warp address trace for contiguous and strided reads. Explain why high occupancy can coexist with low bandwidth.

## I03 · CUDA kernel construction

**I03.01**  Write a grid-stride CUDA C++ kernel and bounds checks

**I03.02**  diagnose divergence and coalescing

**I03.03**  implement reduction and tiled GEMM

**I03.04**  order streams with events

**I03.05**  compare fusion using Nsight traces

**Assessment**  GPU Kernel Lab I. Pass ragged and tiny matrices against a reference. Predict the effect of tile size before profiling. Separate CPU correctness from device evidence.

## I04 · PyTorch and compiler internals

**I04.01**  Trace storage, stride, views and allocator lifetimes

**I04.02**  follow dispatcher and autograd

**I04.03**  capture FX via TorchDynamo and trigger a graph break

**I04.04**  trace IR lowering through Inductor and compare MLIR/XLA

**I04.05**  implement Triton Softmax and RMSNorm

**Assessment**  GPU Kernel Lab II. Test a noncontiguous input, extreme logits and a tail block. Separate compilation cost from steady state and justify fusion with traffic counts.

## I05 · Building an inference engine

**I05.01**  Load weights and establish full-prefix parity

**I05.02**  separate prefill from decode and size KV

**I05.03**  derive online Softmax for FlashAttention

**I05.04**  build page tables and contrast PagedAttention with gather

**I05.05**  schedule continuous batches and chunked prefill

**I05.06**  manage prefix sharing and eviction

**I05.07**  verify speculative and structured decoding

**I05.08**  evaluate quantization, CUDA Graphs and engine choices across vLLM, SGLang and TensorRT-LLM

**Assessment**  MiniVLLM I. Replay mixed-length requests. Compare token IDs and logit error against a reference, prove page conservation after cancellation and report waiting time by prompt length.

## I06 · Collective communication

**I06.01**  Assign ranks and world size

**I06.02**  derive ring AllReduce from ReduceScatter and AllGather

**I06.03**  route tokens with All-to-All

**I06.04**  map NCCL, RDMA and InfiniBand to topology

**I06.05**  reason about overlap and deadlocks

**Assessment**  Draw per-rank messages and verify results with two Gloo processes. Detect mismatched operation order on paper before launching a job.

## I07 · Distributed training

**I07.01**  Establish single-worker gradients and DDP parity

**I07.02**  budget optimizer state with ZeRO and FSDP

**I07.03**  split tensors and schedule pipelines

**I07.04**  partition sequence, context and experts

**I07.05**  balance mixed precision with activation recomputation

**I07.06**  restore distributed checkpoints and compare Megatron-LM with DeepSpeed

**Assessment**  Interrupt at a step boundary and compare the next update with an uninterrupted run. Show how unequal local batch sizes bias naive gradient averaging.

## I08 · Distributed inference

**I08.01**  Place replicas and shards on a topology

**I08.02**  compute distributed KV transfer and offload costs

**I08.03**  split prefill and decode

**I08.04**  balance queues with cache affinity

**I08.05**  recover from a lost worker

**Assessment**  MiniVLLM II. Compare recomputation with transfer at two bandwidths. Refuse a stale KV generation and explain the cost of replay.

## I09 · Service capacity and regressions

**I09.01**  Align host, kernel and communication traces

**I09.02**  compute MFU and bandwidth utilization

**I09.03**  distinguish TTFT, TPOT and ITL

**I09.04**  sweep offered load and measure goodput

**I09.05**  price capacity and design a regression gate

**Assessment**  Replay the same arrivals under two schedulers. Find the first missed latency objective, include queued and failed requests and explain why throughput alone misleads.

## I10 · Systems defense

**I10.01**  Rebuild both projects from a clean checkout

**I10.02**  audit a source path and derive a bound without notes

**I10.03**  diagnose a hidden workload change

**I10.04**  defend deployment and rollback in English

**Assessment**  Submit kernels, engine, raw observations and a decision memo. Exchange the short-prompt workload for long prompts during defense. Withdraw claims that lack matching hardware evidence.
