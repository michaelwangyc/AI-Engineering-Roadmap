# Week 07 — Distributed data and model parallel training

分布式数据并行与模型并行 · 10/05–10/09, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 10/5 — Data parallel training
Replicate a model across workers, partition the minibatch, compute local gradients and aggregate them. With equal-sized local batches, mean gradient is (1/R) Σ_r g_r. AllReduce makes the reduced gradient available at each worker. DDP can overlap communication with backpropagation using gradient buckets. Unequal local batch sizes require weighted aggregation.

### 10/7 — Model parallel training
Tensor parallelism splits operations or parameter matrices within a layer; pipeline parallelism assigns groups of layers to stages. Pipeline microbatches improve utilization, but bubbles remain and activation memory depends on scheduling. Communication across nodes is often more expensive than within a node, so topology influences strategy.

### 10/9 — Recitation 7
Measure single-worker and multi-worker step times with identical effective batch semantics. Report speedup T₁/T_R and efficiency speedup/R, note synchronization and data-loading effects.

**Study check:** sketch forward/backward schedules for two pipeline stages and four microbatches; explain why scaling is not perfectly linear.

## Assigned reading
- DDP
- GPipe
- Megatron-LM

## Official milestone
HW4 due 10/7

