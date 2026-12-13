# I08 · Distributed Inference Infrastructure

[English](I08-Distributed-Inference-Infrastructure.md) · [简体中文](I08-Distributed-Inference-Infrastructure.CN.md) · [Index](README.md) · [← I07](I07-Distributed-Training-Infrastructure.md) · [I09 →](I09-AI-Infrastructure-Performance-Engineering.md)

## Overview and learning objective

Trace a request whose prefill and decode occur on different workers. Decide what state must cross the boundary and when transfer cost outweighs independent scheduling. Use the same weights on both workers and verify logits before evaluating latency.

Prerequisite reading · [12-Inference-KV-Cache](../00-Foundations/01-LLM-Fundamentals/12-Inference-KV-Cache.md)

## Mechanism and data flow

Column-parallel linear layers split output features and concatenate local results; row parallelism splits inputs and sums partial outputs. A pipeline sends hidden activations between layer partitions. Disaggregated serving splits by execution phase: prefill may transfer every layer's prefix KV to decode. A valid transfer includes shape, model identity, dtype, layout, token positions and ownership. Moving tensors without consistent offsets can silently alter rotary phases.

## Derivation and worked example

```math
B_{transfer}=2LTH_{kv}d_hs,\qquad t_{min}=B_{transfer}/BW
```

At L=32, T=4096, eight KV heads, width 128 and two bytes per element, one request has 512 MiB of KV. At an illustrative sustained 25 GiB/s the serialization floor is 20 ms. Include queueing, packing, copy and contention to model actual handoff. The Gloo lab uses the small F01 decoder: rank zero sends all key/value tensors for a three-token prefix, rank one decodes a new token and compares logits with unpartitioned four-token inference.

## Implementation walkthrough

Trace the activation send/receive and the separate KV handoff in distributed_lab.py. The destination allocates expected layer shapes using the known model contract. Production needs a versioned control message and robust shape/dtype validation. Our fixed two-rank protocol validates tensor equivalence on loopback. It does not implement remote admission, an elastic worker pool or a failure-tolerant RPC service.

[KV handoff](distributed_lab.py) · [Tensor parallel projection](labs.py)

From the Infra directory, after the setup described in the index, run

```bash
python distributed_lab.py
```

## Engineering trade-offs and diagnosis

Route by memory headroom, expected prompt/output length and topology. KV offload trades device capacity for link traffic and future restore latency. Prefix affinity saves recomputation only if the destination is healthy and has the intended version. In a retryable handoff, retain a source copy until destination acknowledgment, identify the request generation and deduplicate retries. A transfer interrupted halfway must not make partial KV visible to a decode worker.

## Version the handoff protocol

A receiver needs to distinguish a valid complete generation from a partially transferred one. Allocate destination pages provisionally, validate the layer/shape metadata, copy all chunks, verify completion, then atomically publish the page table for decode. Retry uses a request ID and generation counter. If the destination disappears before acknowledgment, retain or recompute the source prefix according to a declared policy. For the lab model with two layers, three positions, two KV heads, width eight and FP32, the transferred payload is 768 bytes, excluding rendezvous and tensor metadata.

```math
2\times2\times3\times2\times8\times4=768\;\mathrm{bytes}
```

## Independent exercise and English interview

When splitting an input-width dimension of a linear projection, why is concatenation incorrect?

If a remote queue saves 12 ms but moving KV takes at least 20 ms, when might disaggregation still be justified?

[Separate answers](Interview-Answers.md#i08) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://arxiv.org/abs/2401.09670) · [Splitwise](https://arxiv.org/abs/2311.18677)
