# I09 · AI Infrastructure Performance Engineering

[English](I09-AI-Infrastructure-Performance-Engineering.md) · [简体中文](I09-AI-Infrastructure-Performance-Engineering.CN.md) · [Index](README.md) · [← I08](I08-Distributed-Inference-Infrastructure.md) · [I10 →](I10-Capstone-and-Interview-Mastery.md)

## Overview and learning objective

Turn an optimization claim into a reproducible workload comparison. Separate prefill, decode, scheduler and transport costs; choose the service metric before tuning. Reuse F04's paired evaluation and F03's critical-path reasoning.

Prerequisite reading · [10-Latency-Throughput-and-Cost](../00-Foundations/04-AI-Evaluation/10-Latency-Throughput-and-Cost.md)

## Mechanism and data flow

TTFT measures arrival to first token, inter-token latency (ITL) measures consecutive emission gaps, and TPOT averages gaps after the first token for one request. Pooling all gaps weights long outputs more heavily. End-to-end latency includes completion overhead. Throughput counts tokens per wall-clock window; goodput counts completed requests satisfying the quality and latency contract. Hardware efficiency measures answer a different question. MFU divides model FLOPs per second by an applicable theoretical peak; specify whether recomputation and precision are included. Bandwidth utilization similarly needs measured bytes and a named boundary.

## Derivation and worked example

```math
TPOT=(t_N-t_1)/(N-1),\quad G=N_{qualified}/\Delta t,\quad C_s=C_{total}/N_{success}
```

For arrivals at zero and token timestamps 8,11,16 ms, TTFT is 8, ITLs are 3 and 5, and TPOT is 4 ms. A one-token response has no post-first interval. For 100 attempts costing 12 units with 80 qualifying in 20 seconds, goodput is 4/s and cost per qualifying request is .15. Capacity planning needs offered load, length distribution, concurrency and service targets; dividing device token/s by average prompt size mixes prefill and decode work.

## Implementation walkthrough

Read the timestamp collection in Engine.generate. Arrival is shared at start of each replay, including queue wait; first-token timestamps and adjacent differences feed different distributions. The outer benchmark measures complete calls. A fixed seed and greedy decode control workload identity, while repeated trials expose runtime variation. For production capacity planning plot goodput and p95 against offered requests per second and stop increasing load when the service contract fails.

[CPU replay](labs.py) · [Paired service experiment](performance.py)

From the Infra directory, after the setup described in the index, run

```bash
python labs.py
```

## Engineering trade-offs and diagnosis

The lab replays four simultaneous CPU requests with fixed inputs and budgets, two warm-ups and seven measured runs. All generated IDs must match a full-prefix reference before timing is interpreted. Quantiles here describe a small closed workload without a network server. For a deployment regression test pair workloads, alternate order, capture repeated trials and include cold starts, open-loop arrival bursts, timeouts and version metadata. Device events measure kernel intervals while synchronized end-to-end timing includes host overhead.

## Measure an actual admission-policy change

Run performance.py from the Infra directory. It holds model weights and six equal four-token prompts fixed, generates six tokens per request and compares one versus three admission slots. It alternates order across nine trials and drops the first two pairs. A request counts toward goodput only when it completes within ten milliseconds from batch arrival and its generated sequence matches the oracle. The deadline is illustrative. The report preserves the host, count of successes and wall-clock denominator; changing the deadline changes the metric even if timing samples are identical.

```math
G_{pooled}=\frac{\sum_r N_{qualified,r}}{\sum_r T_r}
```

## Independent exercise and English interview

A batch generates 100 tokens in one second for ten users. Can you infer p95 ITL or cost per success from 100 tokens/s?

Kernel time improves 20% but p95 TTFT doubles. Which evidence would distinguish a batch policy regression from a compute regression?

[Separate answers](Interview-Answers.md#i09) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://arxiv.org/abs/1911.02549) · [MLPerf Inference](https://github.com/mlcommons/inference)
