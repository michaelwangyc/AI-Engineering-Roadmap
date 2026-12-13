# I04 · PyTorch Internals and AI Compiler

[English](I04-PyTorch-Internals-and-AI-Compiler.md) · [简体中文](I04-PyTorch-Internals-and-AI-Compiler.CN.md) · [Index](README.md) · [← I03](I03-CUDA-and-GPU-Programming.md) · [I05 →](I05-LLM-Inference-Engine.md)

## Overview and learning objective

Trace a tensor view through eager dispatch, automatic differentiation, graph capture and lowering. Predict storage offsets before inspecting a graph. Distinguish evidence of capture from evidence that a fused machine kernel executed.

Prerequisite reading · [07-Transformer-Block](../00-Foundations/01-LLM-Fundamentals/07-Transformer-Block.md) · [11-Automatic-Differentiation](../00-Foundations/02-ML-DL-Fundamentals/11-Automatic-Differentiation.md)

## Mechanism and data flow

A tensor combines storage, offset, sizes, dtype and strides. Transposing a contiguous [3,5] row-major tensor yields [5,3] strides [1,5] sharing storage. A kernel assuming contiguous rows will silently read wrong elements. The dispatcher chooses implementations based on dispatch keys; autograd records dependencies and saved values for backward. CUDA caching allocators retain freed blocks for reuse, so reserved memory can exceed active tensor memory. An out-of-memory diagnosis should distinguish live tensors, reserved blocks and fragmentation.

## Derivation and worked example

```math
offset(i,j)=offset_0+i\,s_0+j\,s_1
```

For transposed index [2,1], the storage offset is 2×1+1×5=7. The lab captures SiLU(x)×x with TorchDynamo, prints the FX operations and checks eager parity on the strided input. A custom backend returns graph.forward, so this experiment validates capture only. A production Inductor backend may lower to Triton or another target. Graph breaks, shape guards and recompilation can dominate short runs.

## Implementation walkthrough

Inspect compile_lab's capture callback. FX nodes describe operations and dependencies, while eager parity checks their output on a noncontiguous tensor. In the Triton file, one program owns one row. It reads contiguous channel offsets, reduces over lanes and writes only valid elements. This implementation expects contiguous rows; supporting arbitrary strides requires passing strides explicitly or making a measured copy.

[FX capture](labs.py) · [Triton row kernels](../06-Projects/GPU-Kernel-Lab/triton_rows.py)

From the Infra directory, after the setup described in the index, run

```bash
python -m unittest -v test_infra.InfraTests.test_graph test_infra.InfraTests.test_reductions
```

Run the separate [CPU Inductor experiment](compiler_cpu.py) to compile and execute the full graph on noncontiguous float32 inputs [17,5] and [65,5] and compare against eager PyTorch.

```bash
python compiler_cpu.py
```

## Engineering trade-offs and diagnosis

Fusion keeps intermediates in registers or shared memory and avoids global traffic. Stable softmax subtracts a row maximum, exponentiates and reduces a sum. RMSNorm reduces mean square and applies learned weights. Both row kernels mask a non-power-of-two tail; masked softmax lanes must have negative-infinite scores, while masked RMS contributions must be zero. MLIR organizes compiler IR into dialects and lowering passes; XLA uses representations such as HLO. For any compiler compare graph-level equivalence, generated code and actual device timing separately.

## Fusing normalization safely

For RMSNorm, accumulate squares in FP32 before computing the reciprocal square root and scaling. For x=[3,4], unit weights and negligible epsilon, mean square is 12.5 and normalized output is approximately [.848528,1.131371]. In a one-program-per-row design, a wider row may increase registers or exceed practical tile size. A multi-stage reduction then reads/writes partials. For online softmax, combining maxima m₁,m₂ requires rescaling both partial sums to the larger maximum; adding uncorrected partial sums gives an incorrect denominator.

```math
m=\max(m_1,m_2),\quad \ell=\ell_1e^{m_1-m}+\ell_2e^{m_2-m}
```

## Independent exercise and English interview

A fused activation avoids one FP32 intermediate write and later read for one million elements. What traffic could it save?

For width 1025 and block width 2048, what denominator belongs in RMSNorm? What happens if graph capture succeeds but latency increases?

[Separate answers](Interview-Answers.md#i04) · [Experiment record](Quality-Audit.md)

## Primary reading

[Primary source](https://docs.pytorch.org/docs/stable/torch.compiler.html) · [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) · [MLIR](https://mlir.llvm.org/docs/LangRef/) · [XLA](https://openxla.org/xla/architecture)
