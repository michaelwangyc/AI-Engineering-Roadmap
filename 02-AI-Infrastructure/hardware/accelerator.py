"""Compare accelerator results to independent CPU references, then time synchronized calls."""
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
import sys
import numpy as np
import torch

projects = Path(__file__).resolve().parents[2] / "06-Projects"
sys.path[:0] = [str(projects / "MiniVLLM"), str(projects / "GPU-Kernel-Lab")]
from engine import Engine, Sequence, TinyLM
from reference import tiled, softmax, rmsnorm


@torch.inference_mode()
def verify(device):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    cpu = TinyLM().eval()
    model = deepcopy(cpu).to(device)
    engine = Engine(model, pages=12, page_size=2, chunk=2, max_batch=2)
    prompts = [[1,2,3], [4,5,6]]
    ids = torch.tensor(prompts, device=device)
    _, cache = model(ids)
    batch = []
    for i, prompt in enumerate(prompts):
        seq = Sequence(tuple(prompt), 4, engine.pool.reserve(3), length=3)
        engine.pool.store(seq.pages, 0, cache, i)
        batch.append(seq)
    extension = torch.tensor([[7,8],[9,10]], device=device)
    actual, _ = model(extension, engine.pool.gather(batch))
    expected, _ = cpu(torch.cat([ids, extension], dim=1).cpu())
    expected = expected[:, -2:]
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
    print("paged append logits max_abs", float((actual.cpu()-expected).abs().max()))
    for seq in batch:
        engine.pool.free.extend(seq.pages)
    requests = [(p,4) for p in prompts] + [([2],3)]
    oracle = []
    for prompt, budget in requests:
        prefix = prompt.copy()
        for _ in range(budget):
            logits, _ = cpu(torch.tensor([prefix]))
            prefix.append(int(logits[0,-1].argmax()))
        oracle.append(prefix[len(prompt):])
    sync = torch.mps.synchronize if device=="mps" else torch.cuda.synchronize
    samples = []
    for trial in range(7):
        sync()
        start = perf_counter()
        output = engine.generate(requests)
        sync()
        elapsed = 1000*(perf_counter()-start)
        assert [row.generated for row in output] == oracle
        assert sorted(engine.pool.free)==list(range(12))
        if trial>=2:
            samples.append(elapsed)
    print("MiniVLLM 3 requests, 11 tokens, 2 warmups + 5 trials, median ms",round(median(samples),3))
    rng = np.random.default_rng(17)
    a = rng.normal(size=(67,35)).astype("float32")
    b = rng.normal(size=(35,53)).astype("float32")
    x = torch.from_numpy(a).to(device)
    w = torch.ones(35,device=device)
    cases = [("GEMM", x @ torch.from_numpy(b).to(device), tiled(a,b)),
             ("softmax", x.softmax(-1), softmax(a)),
             ("RMSNorm", torch.nn.functional.rms_norm(x,(35,),w,1e-5), rmsnorm(a,np.ones(35,dtype="float32")))]
    for name,result,reference in cases:
        host=result.cpu().numpy()
        np.testing.assert_allclose(host,reference,atol=2e-5,rtol=2e-5)
        print(name,"framework operator FP32 max_abs",float(np.max(np.abs(host-reference))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("device",choices=["cuda","mps"])
    verify(parser.parse_args().device)
