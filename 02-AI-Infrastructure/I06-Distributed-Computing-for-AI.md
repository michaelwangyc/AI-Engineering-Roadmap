# I06 · Distributed Computing for AI

[English](I06-Distributed-Computing-for-AI.md) · [简体中文](I06-Distributed-Computing-for-AI.CN.md) · [Index](README.md) · [← I05](I05-LLM-Inference-Engine.md) · [I07 →](I07-Distributed-Training-Infrastructure.md)

## Overview and learning objective

Choose a collective by specifying who owns each tensor before and after communication. Use actual two-process Gloo results to distinguish rank semantics from a ring traffic model. A rank identifies a participant in a group and world size counts participants.

Prerequisite reading · [10-Networking-TCP-and-RPC](../00-Foundations/03-Computer-Systems/10-Networking-TCP-and-RPC.md) · [11-Distributed-Systems-Fundamentals](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.md)

## Mechanism and data flow

AllReduce reduces corresponding elements and returns the result to every rank. AllGather concatenates rank-owned shards everywhere. ReduceScatter combines corresponding values and leaves only one reduced shard per rank. All-to-All sends a distinct partition to each peer, as in expert dispatch. For rank vectors [1,2] and [3,4], sum-AllReduce yields [4,6] on both; a two-way ReduceScatter leaves [4] and [6]. Consistent dtype, shape, group and collective order are part of the contract.

## Derivation and worked example

```math
V_{sent}=2(p-1)S/p,\qquad T_{ring}\approx2(p-1)\alpha+V_{sent}/B
```

Split S bytes into p equal chunks. Ring reduce-scatter takes p−1 steps with S/p bytes sent per step per rank. All-gather repeats the traffic pattern, giving the factor two. For four ranks and 64 MiB, each sends 96 MiB and receives the same amount. This is per-rank sent traffic, not total link traffic. Small tensors can favor a lower-latency tree. The CPU experiment checks collective semantics, not Gloo's internal algorithm.

## Implementation walkthrough

Run parallel_models.py with one, two and four conceptual ranks. During reduce-scatter each step sends a different chunk to the next rank and adds it into the receiver's matching chunk. Snapshot outgoing chunks before each simulated step to avoid accidental same-step propagation. After all-gather compare every rank with a direct array sum. distributed_lab.py separately executes collectives with two actual processes.

[Ring simulation](parallel_models.py) · [Gloo](distributed_lab.py)

From the Infra directory, after the setup described in the index, run

```bash
python distributed_lab.py
```

## Engineering trade-offs and diagnosis

NCCL schedules collectives over available topology. RDMA permits registered remote memory access without a per-message target CPU copy; InfiniBand is a fabric that can provide RDMA. Registration, transport, NIC/GPU affinity and cross-node bandwidth affect the cost. Overlap starts communication after a gradient bucket is ready, then computes independent work. Dependencies and contention can expose communication on the critical path even when a trace shows overlapping intervals.

## When overlapping communication helps

A gradient bucket that takes six milliseconds to communicate can hide at most four milliseconds behind four milliseconds of independent computation. The exposed tail is at least two milliseconds even before contention. Larger buckets amortize startup but become ready later; smaller buckets launch earlier and pay more startups. Rank placement should favor high-volume groups on fast links. When testing overlap, compare wall time with an otherwise identical serialized schedule, and inspect both operations for slowdowns due to shared memory bandwidth.

```math
T_{exposed}\ge\max(0,T_{comm}-T_{independent})=\max(0,6-4)=2\;\mathrm{ms}
```

## Independent exercise and English interview

For eight ranks and a 128 MiB buffer, compute ring sent volume. Where does topology enter the estimate?

Two ranks hang intermittently after a conditional branch. What would you record before changing transport settings?

[Separate answers](Interview-Answers.md#i06) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html)
