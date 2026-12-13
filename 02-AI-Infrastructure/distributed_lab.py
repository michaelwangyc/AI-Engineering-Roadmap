"""Two real local CPU ranks. File rendezvous; requires local loopback sockets."""
import os
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from datetime import timedelta
from labs import TinyLM


def rank_work(rank, rendezvous, checkpoint):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(17)
        # Collectives with different contracts. Rank order matters for all_gather.
        value=torch.tensor([rank+1.])
        gathered=[torch.zeros_like(value) for _ in range(2)]
        dist.all_gather(gathered,value)
        torch.testing.assert_close(torch.cat(gathered),torch.tensor([1.,2.]))
        dist.all_reduce(value)
        assert value.item()==3
        send=torch.tensor([rank*2+1.,rank*2+2.])
        reduced=torch.empty(1)
        dist.reduce_scatter_tensor(reduced,send)
        torch.testing.assert_close(reduced,torch.tensor([4.+2*rank]))
        routed=torch.empty_like(send)
        dist.all_to_all_single(routed,send)
        torch.testing.assert_close(routed,torch.tensor([1.+rank,3.+rank]))
        model=torch.nn.Linear(2,1,bias=False)
        reference=torch.nn.Linear(2,1,bias=False)
        reference.load_state_dict(model.state_dict())
        ddp=DistributedDataParallel(model)
        opt=torch.optim.SGD(ddp.parameters(),lr=.05,momentum=.9)
        ref_opt=torch.optim.SGD(reference.parameters(),lr=.05,momentum=.9)
        x=torch.tensor([[1.,0.],[0.,1.],[1.,1.],[2.,1.]])
        y=torch.tensor([[1.],[2.],[3.],[4.]])
        for step in range(2):
            opt.zero_grad()
            local=slice(rank*2,rank*2+2)
            (ddp(x[local])-y[local]).square().mean().backward()
            opt.step()
            ref_opt.zero_grad()
            (reference(x)-y).square().mean().backward()
            ref_opt.step()
            torch.testing.assert_close(model.weight,reference.weight)
            if step==0:
                if rank==0:
                    temp=checkpoint+".partial"
                    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":1},temp)
                    os.replace(temp,checkpoint)
                dist.barrier()
                saved=torch.load(checkpoint,weights_only=True)
                with torch.no_grad():
                    model.weight.zero_()
                opt.state.clear()
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
        # Two-stage CPU inference with a real activation transfer.
        hidden=torch.zeros(4,2)
        if rank==0:
            hidden.copy_(x.relu())
            dist.send(hidden,dst=1)
        else:
            dist.recv(hidden,src=0)
            torch.testing.assert_close(model(hidden),reference(x.relu()))
        # Handoff of an actual two-layer KV cache between prefill and decode workers.
        torch.manual_seed(23)
        decoder=TinyLM().eval()
        prompt=torch.tensor([[1,3,5]])
        token=torch.tensor([[7]])
        with torch.inference_mode():
            expected,_=decoder(torch.cat([prompt,token],dim=1))
            if rank==0:
                _,kv=decoder(prompt)
                for key,val in kv:
                    dist.send(key.contiguous(),dst=1)
                    dist.send(val.contiguous(),dst=1)
            else:
                cache=[]
                for block in decoder.blocks:
                    attention=block.attention
                    shape=(1,attention.kv_heads,prompt.shape[1],attention.head_width)
                    pair=(torch.empty(shape),torch.empty(shape))
                    for tensor in pair:
                        dist.recv(tensor,src=0)
                    cache.append(pair)
                actual,_=decoder(token,cache)
                torch.testing.assert_close(actual[:,-1],expected[:,-1],atol=1e-5,rtol=1e-5)
        dist.barrier()
        if rank==0:
            print("2 Gloo ranks: all-gather, all-reduce, reduce-scatter, all-to-all, two DDP updates, checkpoint resume, pipeline activation and KV transfer verified")
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(rank_work,args=((Path(directory)/"rendezvous").as_uri(),directory+"/state.pt"),nprocs=2)
