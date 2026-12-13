# Infra interview answer key

[English](Interview-Answers.md) · [简体中文](Interview-Answers.CN.md)

## I01

[Computer Systems for AI](I01-Computer-Systems-for-AI.md)

Memory requires 8 ms and arithmetic 1.2 ms. Try reducing bytes through reuse or fusion, then check elapsed time and transfers. For irreducible streaming traffic more arithmetic units alone cannot beat 8 ms.

Measure transferred bytes at the same boundary as bandwidth and normalize by output tokens. Fewer bytes per token supports reuse. A point above the roof suggests inconsistent FLOP conventions, cached operands, a different bandwidth boundary or underestimated peak.

## I02

[GPU Architecture and Accelerated Computing](I02-GPU-Architecture-and-Accelerated-Computing.md)

BF16 has a wider exponent range and fewer fraction bits than FP16. Check overflow, per-layer error and task outcomes with the actual accumulation dtype. Measure achieved throughput on the chosen shape and GPU.

Integer division gives three blocks before other limits. Registers or warp slots can bind first. Measure achieved occupancy, memory stalls and throughput on the target GPU; the sector experiment checks address grouping only.

## I03

[CUDA and GPU Programming](I03-CUDA-and-GPU-Programming.md)

Two times 16² times four gives 2048 bytes. Doubling T quadruples shared storage and threads per block for this mapping. Residency, masking and maximum block size can become constraints.

Any index beyond K in either input tile contributes zero. Small shapes can leave most lanes idle and pay two barriers per tile. Compare both kernels at fixed shapes and dtype with matching timing boundaries before claiming acceleration.

## I04

[PyTorch Internals and AI Compiler](I04-PyTorch-Internals-and-AI-Compiler.md)

The logical total is 8,000,000 bytes. Physical memory traffic can differ if the intermediate was cached or if fusion caused register spilling.

Divide by 1025 valid channels. Averaging zero-filled lanes over 2048 changes scale. Separate first compilation, guard misses, materialized contiguous copies, steady device time and synchronization.

## I05

[LLM Inference Engine](I05-LLM-Inference-Engine.md)

Compare per-position logits after prefilling a nonzero prefix and appending a chunk against full-prefix logits. Inject an error after reservation, inspect unique free-page IDs, then run an unrelated prompt and compare with a clean engine.

Release all pages owned by that request, including unused reservations. Check cancellation, fairness, pressure, leaks, queue time and stochastic distribution separately. The lab injects a model failure and verifies the free-page inventory before reuse.

## I06

[Distributed Computing for AI](I06-Distributed-Computing-for-AI.md)

Per rank it is 224 MiB across fourteen logical steps. A slow edge, shared NIC or route contention can change the effective bandwidth or favor a hierarchical collective.

Log rank, group, sequence number, operation, shape and dtype around each collective. If rank zero calls an all-reduce while rank one enters a barrier, changing bandwidth cannot align the protocol. Add bounded timeouts and inspect the first divergent call.

## I07

[Distributed Training Infrastructure](I07-Distributed-Training-Infrastructure.md)

The stated tensors total 12 decimal GB. Add 4 GB if the implementation also keeps FP32 master weights, plus activations, temporary buffers and allocator overhead. Specify which states each sharding scheme partitions.

Momentum, scheduler, scaling, RNG and data cursor can affect the next update. Persist mutually consistent state and publish a completion manifest only after every shard is durable. The local experiment restores weights and momentum; process death during multi-node save and elastic restart are hardware-stage tests.

## I08

[Distributed Inference Infrastructure](I08-Distributed-Inference-Infrastructure.md)

Each shard contributes a partial sum for the same output coordinates. Add them and apply any bias once. Column-sharded output coordinates are disjoint and can be concatenated.

For this request the serial handoff loses at least eight milliseconds. At workload level separate pools may improve goodput or capacity; measure queue distributions and overlap and include failed transfers. For a latency-only decision on this request the given figures favor local decode.

## I09

[AI Infrastructure Performance Engineering](I09-AI-Infrastructure-Performance-Engineering.md)

No. Capture individual emission times, which requests succeeded, their completion deadlines and the incurred cost. A single aggregate token count loses this information.

Record arrival, admission, prefill start/end and first emission. Compare distributions conditional on input length and load. Longer arrival-to-admission with stable prefill suggests batching or queue pressure. Benchmark an unchanged policy as a paired control.

## I10

[Capstone and Interview Mastery](I10-Capstone-and-Interview-Mastery.md)

A missing block barrier can corrupt the final partial tile only on GPU. Compile the CUDA program, run a nonmultiple size against the dense oracle, use a supported synchronization checker, then repeat with larger grids. For network claims compare local Gloo evidence with actual multi-node transport traces.

Test each change independently and then together. Exercise irregular shapes, strides, dtypes, extreme logits, cache boundaries, EOS and failure recovery. Check numerical tolerance and generated output, benchmark matched loads including tails and keep an independently reversible switch for each change. CPU evidence cannot establish a GPU speedup or multi-node reliability.

## Defense

1. Count sectors per warp instruction. Cache can absorb some traffic; verify HBM bytes with device counters.
2. Two phases, three steps each, 16 MiB per step gives 96 MiB sent per rank. Startup, topology and contention still determine time.
3. Positions 3 and 4 map to (page 0, slot 3) and (page 1, slot 0). Compare chunked logits against full-prefix logits with identical weights; argmax alone can hide errors.
4. Size one eliminates last-page slack but lengthens tables. Size sixteen can waste fifteen slots per sequence. Measure real length-dependent slack and index overhead.
5. Verify the same next batch, weights, optimizer moments, LR, RNG and gradient normalization. Then locate the first divergent gradient.
6. Add source queue, prefill, packing, transfer, destination queue and decode. Subtract overlap only for confirmed concurrent work.
7. Key entries by model revision, adapter, tokens, positions and isolation domain. Reference-count immutable pages, copy a partial tail on divergence and decrement only the cancelling owner's references.
