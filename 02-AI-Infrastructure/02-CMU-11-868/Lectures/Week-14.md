# Week 14 — Disaggregated prefill and decode

Prefill 与 Decode 解耦 · 11/23–11/25, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 11/23 — Disaggregated serving
Prefill tends to have higher compute intensity than decode, while decode often reads large model weights and KV caches repeatedly. Colocation can cause interference between prompt ingestion and token streaming. Disaggregation puts stages on separate resources, transfers KV state, and allows independent scaling. The trade-off is extra network traffic, scheduling complexity and possible queue imbalance.

DistServe studies resource partitioning and serving under latency objectives. Goodput counts completed requests satisfying specified service objectives per unit time; aggregate tokens/s alone may conceal unacceptable tail latency.

### 11/25 — Official holiday
No new lecture.

**Study check:** estimate KV transfer time as bytes / effective network bandwidth, then compare it against compute savings from disaggregation.

## Assigned reading
- DistServe


