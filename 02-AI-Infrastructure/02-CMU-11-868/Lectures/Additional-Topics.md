# Additional topics listed in the official syllabus

[Official syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/) · [Course index](../README.md)

Original study notes, not a substitute for the linked slides or papers.

| Topic | Study focus | Official reading |
| --- | --- | --- |
| Disaggregated serving | Compare independent prefill/decode scaling, queueing, cache-transfer cost and SLO goodput. | DistServe |
| Application stack & model serving | Separate API admission, scheduling, runtime, kernels and telemetry; evaluate end-to-end latency and availability. | Triton Inference Server, LightLLM |
| Kernel optimization with Triton | Use blocked programs, explicit strides, vectorized memory loads and stable numerical reductions; benchmark against a reference. | JAX (syllabus reading) |
| Retrieval-augmented language models | Retrieve relevant passages before generation; separate retrieval accuracy, context budget and inference cost. | RAG |
| Nearest-neighbor search | HNSW navigates hierarchical graph layers; measure recall, latency and memory for varying search width. | HNSW |
| Multimodal LLMs | Convert visual/audio features into model-compatible representations; long multimodal sequences alter cache and compute needs. | Flamingo |
| Attention sinks | Preserve selected early tokens alongside a rolling context to stabilize certain streaming attention patterns; test against full-context baseline. | StreamingLLM / Attention Sink |
| Heterogeneous serving | Balance GPU, CPU and other devices; measure offload bandwidth, placement and cache-transfer overhead. | Mooncake, kTransformer |
