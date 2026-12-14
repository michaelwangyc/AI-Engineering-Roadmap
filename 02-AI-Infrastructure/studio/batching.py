"""A model of compulsory traffic and an independent CPU timing experiment."""
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"00-Foundations/03-Computer-Systems"))
from cpu_lab import roofline


def model(b, d=1024, width=4, peak=100, bandwidth=20, reuse=True):
    if min(b,d,width,peak,bandwidth) <= 0:
        raise ValueError("positive parameters required")
    work = 2*b*d*d
    moved = width*((1 if reuse else b)*d*d + 2*b*d)
    return work, moved, roofline(peak, bandwidth, work/moved)


def bench():
    import torch
    torch.manual_seed(7)
    torch.set_num_threads(1)
    w = torch.randn(1024,1024,dtype=torch.float32)
    for b in [1,8,16,64]:
        x = torch.randn(b,1024,dtype=torch.float32)
        out = torch.empty_like(x)
        reference = (x.double()@w.double()).float()
        torch.mm(x,w,out=out)
        torch.testing.assert_close(out,reference,atol=2e-4,rtol=1e-4)
        times = []
        for i in range(35):
            start = time.perf_counter_ns()
            torch.mm(x,w,out=out)
            if i>=5:
                times.append(time.perf_counter_ns()-start)
        t = statistics.median(times)
        print(b, "batch us",round(t/1000,3),"us/row",round(t/1000/b,3),
              "GFLOP/s",round(model(b)[0]/t,3))


if __name__ == "__main__":
    for b in [1,8,16,64]:
        print(b,model(b),model(b,reuse=False))
    if "--bench" in sys.argv:
        bench()
