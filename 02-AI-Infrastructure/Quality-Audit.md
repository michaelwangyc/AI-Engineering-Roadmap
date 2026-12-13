# AI Infrastructure Engineering · 验收与实测

The release covers I01–I10, both capstone projects, the portable reference implementations and the single-host experiments below. 中文、英文教材与独立面试答案均从章节目录进入。[中文目录](README.CN.md) · [English index](README.md)

## Chapter evidence

| Chapter | Executed evidence | Scope of the result |
|---|---|---|
| I01 | [F03 Roofline reuse](labs.py) and [projection calculations](test_worked_examples.py) | Arithmetic intensity and a predicted ridge crossing at batch six under the stated memory model. F03 remains the source for CPU traversal. |
| I02 | [Warp address grouping](labs.py) and occupancy arithmetic | Four versus 32 sectors for the example strides. This is an address model. |
| I03 | [Ragged FP32 GEMM](../06-Projects/GPU-Kernel-Lab/reference.py), dense oracle | 67×35 by 35×53, seed 17, maximum absolute difference 3.814697265625e−6. Naive and tiled CUDA sources include their own device oracle. |
| I04 | [FX capture](labs.py), [CPU Inductor](compiler_cpu.py), CPU reductions | Captured SiLU and multiplication on a stride-(1,5) tensor. Compiled Inductor forward passed eager parity on transposed FP32 inputs [17,5] and [65,5]. |
| I05 | [MiniVLLM](../06-Projects/MiniVLLM/README.md) | Mixed-length replay agreed token-for-token with full-prefix inference. Tests check checkpoint loading, page contents, appended logits, release on EOS and exceptions. |
| I06 | [Two local Gloo ranks](distributed_lab.py) and [ring simulation](parallel_models.py) | Real all-reduce, all-gather, reduce-scatter and all-to-all checked numerically. Four simulated ring ranks summed to [24,28,32,36] on every rank. |
| I07 | [DDP and checkpoint recovery](distributed_lab.py) | Two real CPU ranks each processed two examples. Two momentum-SGD updates matched a full-batch reference, including the update after clearing and restoring model and optimizer state. |
| I08 | [Local activation and KV handoff](distributed_lab.py) | A pipeline stage received activations; another experiment transferred 768 payload bytes of KV across processes. Next-token logits matched a full four-token forward. Column-sharded projection separately matched dense output. |
| I09 | [Mixed replay](labs.py) and [paired concurrency experiment](performance.py) | Same weights, fixed inputs, checked generated IDs. Timings and measurement populations below. |
| I10 | [GPU Kernel Lab](../06-Projects/GPU-Kernel-Lab/README.md), [MiniVLLM](../06-Projects/MiniVLLM/README.md), [defense and answers](Interview-Answers.md#i10) | Both CPU project paths passed. GPU and cluster execution gates are listed below. |

## Environment and measured results

Apple M2 Pro, 10 CPU cores, 16 GB unified memory, Darwin 25.5.0 arm64, Python 3.12.0, NumPy 2.2.6 and PyTorch 2.15.0. The engine uses one PyTorch CPU thread, FP32, seed 17 and a two-layer model of width 32 with four query heads and two KV heads. Wall-clock timing uses a monotonic performance counter. The 18 Infra unit/integration and numerical tests passed. The two-process Gloo run, CPU compiler experiment and benchmarks ran separately.

| CPU replay | Workload | Observed result |
|---|---|---|
| Mixed requests | Prompt lengths 5,5,2,1; budgets 8,8,6,4; three admission slots; chunk size four; page size four. Two warm-up runs and seven measured. | Median workload 6.212 ms. Aggregate output 4,134.72 tokens/s. Pooled request TTFT p95 4.815 ms. Pooled inter-token gap p95 0.856 ms. |
| Paired scheduler comparison | Six equal four-token prompts, six generated IDs each, chunk four, page size four. One versus three slots, alternating order, two warm-up pairs and seven measured pairs. All requests arrive at time zero. | One slot: median 11.033 ms, 35/42 requests within 10 ms, 453.20 qualifying requests/s. Three slots: median 4.272 ms, 42/42 within 10 ms, 1,367.51 qualifying requests/s. |

Mixed-replay throughput divides all output tokens by total measured workload time. TTFT includes local admission wait, and ITL excludes the first emission per request. Neither includes network transit. The paired experiment uses a different workload and an illustrative 10 ms completion deadline. Its 42 requests per condition are repeated synthetic inputs. Timing will vary with host and load. The pipeline finish times [8,14,15] from parallel_models.py are simulated time units. The quantization example measured maximum reconstruction error 0.0007874015748031149 for its two test rows.

## Hardware validation boundary · 硬件验证边界

- **CPU 实测。** 教材、参考内核、分页引擎、CPU 编译、单机双进程通信、训练恢复、激活与 KV 传输及 CPU 基准均实际运行。检查点测试覆盖同一规模下重载模型与动量后的下一步，并未注入真实节点宕机。
- **CUDA 与 Triton 待硬件验证。** 本机无可用 CUDA 设备或 nvcc。CUDA C++ 朴素与分块 GEMM、Triton softmax/RMSNorm 已提供源码、形状、数值基线和运行方法。尚无 CUDA 构建、设备一致性、Nsight 指标、Tensor Core 利用率或 GPU 加速比实测。[GPU 复测步骤](../06-Projects/GPU-Kernel-Lab/README.CN.md)
- **集群待验证。** 双 rank Gloo 使用同一主机。NCCL、NVLink、RDMA、跨节点负载均衡、故障恢复及弹性重分片需要真实设备与拓扑。环形通信量、流水线气泡与容量推导属于模型值。
- **Serving 边界。** MiniVLLM 是同步 CPU 教学引擎，采用等长分组、请求私有页及 dense gather。生产分页 GPU 内核、跨请求前缀共享、长时间在线负载与服务级可靠性属于后续硬件及系统验证。

## GitHub publication and independent rerun · 发布核验

Curriculum and projects were read from a clean GitHub clone at [7138644](https://github.com/michaelwangyc/AI-Engineering-Roadmap/commit/7138644d8f9551b335fccd682db13a2db721b58b). That clone passed all 18 Infra tests and all 104 Foundation regressions (14 + 29 + 33 + 28). Both MiniVLLM README examples executed. The separate two-rank collective, DDP, restore, activation and KV handoff run passed, as did the independent Inductor CPU experiment.

Chrome opened the 20 English and Chinese lesson pages at that revision. All 40 expected display equations generated MathML without a math-error element. A separate check verified reciprocal language links and identical mathematical and shell examples across languages, resolved 303 local references in the track and project documents, and obtained HTTP 200 for all 23 distinct external reading URLs in that check.

**验收结论。** I01–I10 双语教材、两项综合项目的源码与 CPU 阶段、单机双进程验证、面试参考答案及真实测量记录已发布并复核。以上结论限于列出的环境与实验，GPU 和多节点硬件阶段仍待实机验证。

## Hardware run

**2026-12-13 · Apple M2 Pro, macOS 26.5.1 arm64, FP32.** The host-level probe found an available Metal device via PyTorch MPS. PyTorch reported CUDA build None, zero CUDA devices, Gloo available and NCCL unavailable. Triton, nvcc, nvidia-smi and Slurm were absent. No multi-node NVIDIA allocation was exposed to this run. [Reproduction / 一键脚本及集群参数](hardware/README.md)

| 本次实际运行 | 结果与范围 |
|---|---|
| MiniVLLM on Apple GPU | Disabled MPS CPU fallback. Seed 17, two three-token prompts with budgets four and a one-token prompt with budget three. All 11 generated IDs matched full-prefix CPU inference; free-page inventory restored. Paged append logits max absolute error 3.814697265625e−6. Synchronized workload median **20.724 ms** over five runs after two warm-ups. |
| GPU Kernel Lab numerical targets on Metal | PyTorch MPS 67×35 by 35×53 GEMM vs NumPy tiled reference: max absolute error 3.814697265625e−6. Row softmax and weighted RMSNorm on 67×35: 4.470348358154297e−8 and 4.76837158203125e−7. These are framework-operator comparisons on Apple hardware. |
| Local distributed rehearsal | Two actual CPU Gloo ranks on one host confirmed 1 MiB AllReduce and 768-byte KV transfer. Worst-rank median collective time **0.820 ms** across five synchronized trials after two warm-ups. Destination append logits matched full-prefix logits. The existing 18-test suite and the existing two-process DDP/checkpoint/collectives experiment also passed. |
| NVIDIA single GPU / multiple nodes | Unexecuted here: custom CUDA GEMM build/device timing, Triton kernels, synccheck, multi-node NCCL and transport characterization. The script provides strict single-GPU and multi-node targets plus a local target that reports unavailable stages. |

The MPS timing includes host scheduling and device synchronization. The local Gloo measurement is a communication rehearsal on one machine. Neither is used to estimate NVIDIA speedup or network-fabric throughput.
