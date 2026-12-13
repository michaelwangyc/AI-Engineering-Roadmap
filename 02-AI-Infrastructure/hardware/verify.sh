#!/usr/bin/env bash
# Run from any directory. Set PYTHON to select an existing PyTorch environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
infra=$(dirname "$here")
kernel="$infra/../06-Projects/GPU-Kernel-Lab"
py=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
case "${1:-local}" in
  local)
    "$py" -c 'import platform, torch, importlib.util; print(platform.platform(), "torch", torch.__version__, "CUDA build", torch.version.cuda, "devices", torch.cuda.device_count(), "MPS", torch.backends.mps.is_available(), "Triton",bool(importlib.util.find_spec("triton")), "NCCL",torch.distributed.is_nccl_available())'
    (cd "$infra" && "$py" -m unittest discover -q)
    "$py" "$infra/distributed_lab.py"
    "$py" -m torch.distributed.run --master-addr=127.0.0.1 --master-port="${LOCAL_TEST_PORT:-29683}" --nproc-per-node=2 "$here/cluster.py" gloo
    if "$py" -c 'import torch,sys; sys.exit(not torch.cuda.is_available())'; then
      "$py" "$here/accelerator.py" cuda
      if command -v nvcc >/dev/null; then "$0" gemm; else echo "SKIP CUDA C++: nvcc unavailable"; fi
      if "$py" -c 'import triton'; then "$0" triton; else echo "SKIP Triton: package unavailable"; fi
    elif "$py" -c 'import torch,sys; sys.exit(not torch.backends.mps.is_available())'; then
      PYTORCH_ENABLE_MPS_FALLBACK=0 "$py" "$here/accelerator.py" mps
      echo "SKIP NVIDIA CUDA/Triton: no CUDA device"
    else
      echo "SKIP accelerator execution: no available CUDA or Metal device"
    fi
    echo "Multi-node NCCL requires the nccl or slurm target."
    ;;
  cuda)
    if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; fi
    "$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU unavailable"; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name())'
    "$py" "$here/accelerator.py" cuda
    "$0" gemm
    "$0" triton
    ;;
  gemm)
    command -v nvcc >/dev/null || { echo "Missing NVIDIA CUDA compiler nvcc" >&2; exit 2; }
    build=$(mktemp -d)
    trap 'rm -f "$build/gemm"; rmdir "$build"' EXIT
    nvcc --version
    nvcc -O3 "-arch=${CUDA_ARCH:-native}" "$kernel/gemm.cu" -o "$build/gemm"
    "$build/gemm"
    if command -v compute-sanitizer >/dev/null; then
      compute-sanitizer --tool synccheck --error-exitcode 3 "$build/gemm"
    else
      echo "SKIP synccheck: compute-sanitizer unavailable"
    fi
    ;;
  triton)
    "$py" -c 'import torch,triton; assert torch.cuda.is_available(); print("Triton",triton.__version__,"device",torch.cuda.get_device_name())'
    "$py" "$kernel/triton_rows.py"
    ;;
  slurm)
    : "${SLURM_JOB_NODELIST:?run inside a multi-node GPU allocation}"
    : "${SLURM_NNODES:?missing Slurm node count}"
    (( SLURM_NNODES >= 2 )) || { echo "Need at least two allocated nodes" >&2; exit 2; }
    export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
    export NNODES="$SLURM_NNODES" MASTER_PORT="${MASTER_PORT:-29500}"
    srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --gpus-per-task=1 "$here/verify.sh" nccl
    ;;
  nccl)
    : "${MASTER_ADDR:?set to reachable rank-zero host}"
    : "${NNODES:?set to number of distinct nodes}"
    node_rank=${NODE_RANK:-${SLURM_NODEID:-}}
    : "${node_rank:?set NODE_RANK on each node}"
    (( NNODES >= 2 )) || { echo "Need at least two nodes" >&2; exit 2; }
    "$py" -c 'import torch; assert torch.cuda.is_available() and torch.distributed.is_nccl_available(), "CUDA/NCCL unavailable"; print("torch",torch.__version__,"CUDA",torch.version.cuda,"NCCL",torch.cuda.nccl.version(),"GPU",torch.cuda.get_device_name())'
    "$py" -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=1 --node-rank="$node_rank" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" "$here/cluster.py" nccl
    ;;
  *) echo "Usage: $0 {local|cuda|gemm|triton|slurm|nccl}" >&2; exit 2 ;;
esac
