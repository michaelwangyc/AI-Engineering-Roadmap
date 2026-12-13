# I07 · Distributed Training Infrastructure

[English](I07-Distributed-Training-Infrastructure.md) · [简体中文](I07-Distributed-Training-Infrastructure.CN.md) · [Index](README.md) · [← I06](I06-Distributed-Computing-for-AI.md) · [I08 →](I08-Distributed-Inference-Infrastructure.md)

## Overview and learning objective

Reproduce one optimizer update with a global batch, then split the same batch across two CPU ranks. Check both model parameters and a second update after restoring optimizer state. Use the resulting invariant to reason about larger parallelism strategies.

Prerequisite reading · [11-Training-Alignment](../00-Foundations/01-LLM-Fundamentals/11-Training-Alignment.md)

## Mechanism and data flow

DDP replicates parameters, evaluates local examples and synchronizes gradients. For equally sized local batches, averaging local mean gradients gives the global mean. When masks leave different valid-token counts, blindly averaging local means changes the training objective. Instead accumulate local loss sums and normalize by the global scored count, accounting for the framework's gradient averaging. Buckets can overlap backward computation with communication.

## Derivation and worked example

```math
g=\frac{\sum_r n_r g_r}{\sum_r n_r}
```

If ranks score one and three tokens with mean gradients 2 and 6, the correct global gradient is (2+18)/4=5; an equal rank average gives 4. The lab uses two examples per rank, compares two momentum-SGD updates to a full-batch reference, atomically publishes a checkpoint at the first step, clears state, reloads and checks the next step. This tests same-world-size restore on one host; elastic resharding also requires metadata describing ownership and progress.

## Implementation walkthrough

Inspect local slicing and DDP backward in distributed_lab.py. The reference begins with identical parameters but sees the entire batch. The saved optimizer momentum must be reloaded before the second update. For a different experiment, vary microbatch count in stage_times; in a balanced forward-only pipeline, p stages of duration t and m microbatches need (p+m−1)t. Backward scheduling, communication and activation storage require a different model.

[DDP and checkpoint](distributed_lab.py) · [Pipeline schedule](parallel_models.py)

From the Infra directory, after the setup described in the index, run

```bash
python distributed_lab.py
```

## Engineering trade-offs and diagnosis

ZeRO progressively partitions optimizer states, gradients and parameters. FSDP can gather parameter shards for computation and reduce-scatter gradients, exchanging bandwidth for lower residency. Tensor parallelism partitions matrix dimensions within a layer. Pipeline parallelism assigns layer ranges to stages and uses microbatches to reduce bubbles. Sequence and context parallelism partition sequence-related activation or attention work; expert parallelism dispatches tokens across expert owners. Activation checkpointing trades recomputation for saved activations. Mixed precision must define compute, accumulation and optimizer dtypes. Megatron-LM and DeepSpeed combine these techniques; inspect per-stage memory, communication groups and checkpoint format before comparing configurations.

## Choose the first parallel dimension

If the model fits on one GPU and many independent examples are available, data parallelism gives a simple baseline. If optimizer state dominates, shard it before splitting every layer. If a layer itself exceeds capacity, tensor sharding addresses within-layer residency but adds latency-sensitive collectives. For balanced four-stage forward-only pipelining with eight microbatches, the ideal utilization is 8/11≈72.7%. More microbatches reduce fill/drain bubbles, but tiny microbatches can harm GEMM utilization. Training schedules also retain or recompute activations and perform backward work.

```math
U_{forward}=\frac{m}{m+p-1}=\frac{8}{11}
```

## Independent exercise and English interview

A 1-billion-parameter model uses two-byte parameters, two-byte gradients and two FP32 Adam moments. Estimate these persistent tensors before sharding.

Why can a resumed model match the saved weights but diverge on its next training step? What is required beyond the lab for fault tolerance?

[Separate answers](Interview-Answers.md#i07) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [ZeRO](https://arxiv.org/abs/1910.02054) · [Megatron-LM](https://arxiv.org/abs/1909.08053) · [DeepSpeed](https://github.com/microsoft/DeepSpeed)
