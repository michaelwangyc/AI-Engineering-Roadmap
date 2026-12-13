"""Shared CPU experiments for I01-I10. Run from any working directory."""
from pathlib import Path
import math
import platform
import statistics
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
for folder in ("00-Foundations/03-Computer-Systems","06-Projects/MiniVLLM","06-Projects/GPU-Kernel-Lab"):
    sys.path.insert(0,str(ROOT/folder))
from cpu_lab import roofline,touched_lines
from engine import Engine,TinyLM
from reference import tiled,softmax,rmsnorm


def sectors(stride):
    return touched_lines(range(0,32*stride,stride),32)


def traffic(size_bytes,ranks):
    return 2*(ranks-1)*size_bytes/ranks


def tensor_parallel(x,w):
    shards=torch.tensor_split(w,2,dim=1)
    return torch.cat([x@part for part in shards],dim=1)


def compile_lab():
    def fused(x):
        return torch.nn.functional.silu(x)*x
    graphs=[]
    def capture(graph,inputs):
        graphs.append(graph)
        return graph.forward
    compiled=torch.compile(fused,backend=capture,fullgraph=True)
    x=torch.arange(15,dtype=torch.float32).reshape(3,5).T
    out=compiled(x)
    torch.testing.assert_close(out,fused(x))
    print("FX capture:",len(graphs),"graph(s), transposed stride",x.stride(),
          "ops",[str(n.target) for n in graphs[0].graph.nodes if n.op.startswith("call")])
    return out


@torch.inference_mode()
def greedy(model,prompt,n):
    ids=list(prompt)
    for _ in range(n):
        logits,_=model(torch.tensor([ids]))
        ids.append(int(logits[0,-1].argmax()))
    return ids[len(prompt):]


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    print(platform.system(),platform.release(),platform.machine(),sys.version.split()[0],
          "numpy",np.__version__,"torch",torch.__version__)
    print("I01 roofline GFLOP/s",roofline(100,20,2),"I02 warp sectors",sectors(4),sectors(128))
    rng=np.random.default_rng(17)
    a=rng.standard_normal((67,35)).astype("float32")
    b=rng.standard_normal((35,53)).astype("float32")
    actual=tiled(a,b)
    np.testing.assert_allclose(actual,a@b,atol=1e-5,rtol=1e-5)
    print("I03 ragged GEMM max abs",float(np.max(np.abs(actual-a@b))))
    compile_lab()
    model=TinyLM().eval()
    engine=Engine(model,pages=24,page_size=4,max_batch=3,chunk=4)
    requests=[([1,2,3,4,5],8),([5,4,3,2,1],8),([3,2],6),([7],4)]
    expected=[greedy(model,p,n) for p,n in requests]
    durations=[]; first=[]; intervals=[]
    for trial in range(9):
        start=time.perf_counter()
        states=engine.generate(requests)
        elapsed=time.perf_counter()-start
        assert [s.generated for s in states]==expected
        if trial>=2:
            durations.append(elapsed)
            first.extend(s.times[0] for s in states)
            intervals.extend(g for s in states for g in np.diff(s.times))
    print("I05/I09 CPU engine 4 requests, 26 output tokens; 2 warmups, 7 repeats")
    print("median workload ms",round(statistics.median(durations)*1000,3),
          "aggregate output tok/s",round(7*26/sum(durations),2),
          "TTFT p95 ms",round(float(np.percentile(first,95))*1000,3),
          "ITL p95 ms",round(float(np.percentile(intervals,95))*1000,3))
    print("I06 ring sent MiB/rank",traffic(64,4))
    x=torch.randn(3,5);w=torch.randn(5,7)
    torch.testing.assert_close(tensor_parallel(x,w),x@w)
    print("I08 column-sharded linear CPU parity [3,7]")


if __name__=="__main__":
    main()
