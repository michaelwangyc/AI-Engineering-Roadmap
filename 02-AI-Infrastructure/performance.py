"""Measured CPU workload service metrics. Run alongside labs.py for a queueing experiment."""
from time import perf_counter
import numpy as np
import torch
from labs import Engine,TinyLM,greedy


def summarize(rows,wall,deadline):
    qualified=sum(row.times[-1] <= deadline for row in rows)
    return qualified,qualified/wall,sum(len(row.generated) for row in rows)/wall


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model=TinyLM().eval()
    requests=[([1,2,3,4],6)]*6
    expected=greedy(model,*requests[0])
    engines={b:Engine(model,pages=32,page_size=4,max_batch=b,chunk=4) for b in (1,3)}
    stats={b:[] for b in engines}
    for trial in range(9):
        for b in ((1,3) if trial%2==0 else (3,1)):
            start=perf_counter()
            rows=engines[b].generate(requests)
            wall=perf_counter()-start
            assert all(row.generated==expected for row in rows)
            if trial>=2:
                stats[b].append((wall,*summarize(rows,wall,.010)))
    for b,values in stats.items():
        times,counts,_,_=np.array(values).T
        print(f"slots={b} median_ms={np.median(times)*1000:.3f} "
              f"deadline_met={int(counts.sum())}/42 goodput_req_s={counts.sum()/times.sum():.2f} "
              f"output_tok_s={252/times.sum():.2f}")


if __name__=="__main__":
    main()
