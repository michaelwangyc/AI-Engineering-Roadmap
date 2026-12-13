"""torchrun worker: /gloo is a local rehearsal; /nccl requires separate machines."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import socket
import sys
from time import perf_counter
import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"06-Projects/MiniVLLM"))
from engine import TinyLM


@torch.no_grad()
def check(backend):
    local = int(os.environ["LOCAL_RANK"])
    if backend=="nccl":
        torch.cuda.set_device(local)
        device=torch.device("cuda",local)
    else:
        device=torch.device("cpu")
    dist.init_process_group(backend,timeout=timedelta(seconds=90))
    try:
        rank=dist.get_rank()
        world=dist.get_world_size()
        hosts=[None]*world
        dist.all_gather_object(hosts,socket.gethostname())
        if world<2 or (backend=="nccl" and len(set(hosts))!=world):
            raise RuntimeError("need at least two ranks; NCCL launcher requires one rank per distinct hostname")
        # All ranks contribute independent values; validate all 1 MiB of output.
        count=262144
        x=torch.empty(count,device=device,dtype=torch.float32)
        times=[]
        for trial in range(7):
            x.fill_(rank+1)
            dist.barrier()
            if backend=="nccl": torch.cuda.synchronize()
            start=perf_counter()
            dist.all_reduce(x)
            if backend=="nccl": torch.cuda.synchronize()
            elapsed=torch.tensor(perf_counter()-start,device=device,dtype=torch.float64)
            dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
            assert torch.all(x==world*(world+1)//2).item()
            if trial>=2: times.append(elapsed.item()*1000)
        torch.manual_seed(17)
        model=TinyLM().eval().to(device)
        prefix=torch.tensor([[1,3,5]],device=device)
        token=torch.tensor([[7]],device=device)
        if rank==0:
            _,cache=model(prefix)
            for pair in cache:
                for t in pair: dist.send(t.contiguous(),dst=world-1)
        elif rank==world-1:
            state=[]
            for block in model.blocks:
                attn=block.attention
                shape=(1,attn.kv_heads,3,attn.head_width)
                pair=(torch.empty(shape,device=device),torch.empty(shape,device=device))
                for t in pair: dist.recv(t,src=0)
                state.append(pair)
            got,_=model(token,state)
            reference,_=model(torch.cat([prefix,token],dim=1))
            torch.testing.assert_close(got[:,0],reference[:,-1],atol=1e-4,rtol=1e-4)
        dist.barrier()
        if rank==0:
            print("PASS",backend,"hosts",len(set(hosts)),"ranks",world,
                  "1 MiB all-reduce worst-rank median ms",round(sorted(times)[2],3),
                  "KV handoff 768 bytes; destination logits matched")
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["nccl","gloo"])
    check(parser.parse_args().backend)
