# GPU Kernel Lab

[简体中文](README.CN.md) · [I03](../../02-AI-Infrastructure/I03-CUDA-and-GPU-Programming.md) · [I04](../../02-AI-Infrastructure/I04-PyTorch-Internals-and-AI-Compiler.md)

## Stage 1 · CPU oracle

From the Infra directory run `python -m unittest -v test_infra.InfraTests.test_irregular_tiles test_infra.InfraTests.test_reductions`. The NumPy tiled reference uses the same K-partition as a block GEMM. Torch independently checks stable softmax and weighted RMSNorm. The irregular GEMM case (67,35) × (35,53) was executed in FP32 with seed 17. [Results and verification boundary](../../02-AI-Infrastructure/Quality-Audit.md)

## Stage 2 · CUDA C++ GEMM

On a CUDA development host with an NVIDIA GPU, run the following from this directory. Select the target architecture supported by the device/toolkit when building for another host.

```bash
nvcc -O3 -arch=native gemm.cu -o gemm
./gemm
compute-sanitizer --tool synccheck ./gemm
ncu --set basic ./gemm
```

[gemm.cu](gemm.cu) includes a naive global-memory kernel, shared-memory tiled version, host oracle, error checks and CUDA-event timing. Both use identical deterministic inputs, dimensions and FP32 accumulation. Each variant warms once and times 100 launches; transfer and initialization are outside the timing window. Record driver, GPU, clocks, build flags and run order. Vary dimensions and tile size before interpreting a speed difference.

## Stage 3 · Triton reductions

On an environment with a compatible CUDA PyTorch and Triton installation, run `python triton_rows.py`. Each program handles one contiguous row, uses FP32 intermediates and masks invalid lanes. Widths 1, 17, 1024 and 1025 exercise singletons and ragged final blocks. Compare with PyTorch before profiling. If changing the implementation to process arbitrary views, add stride arguments and noncontiguous parity tests.

## Failure analysis

An output-only bounds check does not protect out-of-range input loads on the last K tile. Conversely, returning inactive output threads early can break collective block synchronization. After any change, inspect numerical output and synchronization independently. For softmax, zero padding before the exponential changes the normalization mass. For RMSNorm the reduction denominator is the true width. CPU references were executed; CUDA compilation, device execution, Triton parity and GPU timings require the hardware stage.

[One-command hardware validation and Apple GPU results](../../02-AI-Infrastructure/hardware/README.md)
