# MiniVLLM and GPU Kernel Lab hardware validation · 硬件验收

Run from the repository root with an activated PyTorch environment. Set `PYTHON=/path/to/python` to select another interpreter. The script uses installed dependencies and writes CUDA build artifacts to a temporary directory. On every participating host use the same commit, Python environment and compatible drivers. [Quality report / 质量报告](../Quality-Audit.md#hardware-run)

| Target | Command | Evidence on success |
|---|---|---|
| Available local hardware | `./02-AI-Infrastructure/hardware/verify.sh local` | CPU regressions, two local Gloo ranks, then available CUDA or MPS checks. Missing NVIDIA components are printed as SKIP. |
| Full single NVIDIA GPU | `./02-AI-Infrastructure/hardware/verify.sh cuda` | MiniVLLM accelerator parity, NVCC build, naive and tiled CUDA GEMM correctness and event timing, Triton softmax and RMSNorm parity. Missing required components exit nonzero. |
| CUDA C++ only | `./02-AI-Infrastructure/hardware/verify.sh gemm` | Both kernels against the dense oracle, then synchronization checking when compute-sanitizer is installed. |
| Triton only | `./02-AI-Infrastructure/hardware/verify.sh triton` | Installed CUDA/Triton versions, numerical checks on widths 1, 17, 1024 and 1025. |
| Multiple NVIDIA nodes under Slurm | `./02-AI-Infrastructure/hardware/verify.sh slurm` | Inside an existing allocation of at least two nodes, starts one task and GPU per node, runs NCCL and checks the cross-host KV handoff. |

**Environment.** The measured local run used Python 3.12.0, PyTorch 2.15.0 and NumPy 2.2.6. On a Linux CUDA host install a CUDA-enabled PyTorch build, its compatible Triton package, NumPy and an NVIDIA CUDA toolkit compatible with the driver and host compiler. The GEMM build defaults to `nvcc -O3 -arch=native`; set `CUDA_ARCH=sm_80` for a matching target if native detection is unavailable. The CUDA target prints device and version information. An NCCL-enabled PyTorch build is required on each cluster node. The two-process local rehearsal uses Gloo and TCP port 29683; override with `LOCAL_TEST_PORT` if needed.

**Without Slurm.** On two machines with distinct hostnames, a reachable coordinator and peer network connectivity, run the same command below on each node, setting `NODE_RANK=0` on the coordinator and `NODE_RANK=1` on its peer. Replace the example coordinator name with the actual routable hostname. Start both within the rendezvous timeout. For more nodes use consecutive ranks and set NNODES accordingly.

```bash
MASTER_ADDR=gpu-node-0 MASTER_PORT=29500 NNODES=2 NODE_RANK=0 \
  ./02-AI-Infrastructure/hardware/verify.sh nccl
```

**测量定义。** MiniVLLM 采用相同 FP32 权重，在 CPU 重算完整前缀作为独立基线。设备端验证页回收、跨页 KV 追加 logits，以及全部请求的贪心 token。计时前后同步设备，预热两轮、测五轮，记录整批墙钟中位数。Metal 使用 PyTorch MPS 且关闭 CPU 回退；算子结果仅覆盖框架的 Metal 实现。对应 NVIDIA 路径需通过 CUDA 主机上的独立检查。

**跨节点判据。** 每台主机一个 rank、一个 GPU，要求不同物理节点具备不同主机名。先做 1 MiB FP32 AllReduce，逐元素验证；每次先屏障、同步设备再计时，取本轮最慢 rank 的时间，预热两次、记录五次中位数。随后 rank 0 从真实模型提取三 token 前缀的 768 字节 KV，发送给最后一个 rank；接收端追加一个 token 后与整前缀 logits 对照。打印的主机数、后端及 PASS 共同构成证据。该流程验证 NCCL 跨节点功能，具体是否经过 RDMA、NVLink 或其他传输还需结合实际拓扑和 NCCL 传输日志确认。

**判读。** local 成功表示通过该主机实际执行的检查。报告 NVIDIA 单卡验收时使用 cuda 的退出状态和完整输出；集群验收另用 nccl 或 slurm。保留 Git SHA、环境版本、设备型号、各节点退出状态及输出。CUDA GEMM 的计时覆盖预热后的内核，不含主机到设备传输。MPS 与 Gloo、CUDA 与 NCCL 的结果分别记录。
