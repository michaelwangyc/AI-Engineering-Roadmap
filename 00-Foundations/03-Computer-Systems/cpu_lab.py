"""Chapter reference calculations. Python 3.10+ standard library."""
import math
import statistics
import itertools


def cpu_seconds(instructions,cpi,hz):
    return instructions*cpi/hz


def pipeline_cycles(items,stages):
    return stages+items-1 if items else 0


def memory_time(l1,miss1,l2,miss2,ram):
    return l1+miss1*(l2+miss2*ram)


def touched_lines(addresses,line_bytes):
    return len({a//line_bytes for a in addresses})


def translate(address,page_size,frames):
    page,offset=divmod(address,page_size)
    return frames[page]*page_size+offset


def fifo_response(durations):
    return list(itertools.accumulate(durations))


def resident_model(shared,private,workers):
    return shared+private*workers


def replay_increment(events):
    x=0
    local={}
    for worker,op in events:
        if op=='read':
            local[worker]=x
        else:
            x=local[worker]+1
    return x


def io_waves(items,limit,service):
    return math.ceil(items/limit)*service


def rpc_seconds(rtt,request,reply,rate,service):
    return rtt+(request+reply)/rate+service


def minimum_overlap(n,reads,writes):
    return max(0,reads+writes-n)


def read_amplification(blocks,block_bytes,records,record_bytes):
    return blocks*block_bytes/(records*record_bytes)


def overall_speedup(fraction,factor):
    return 1/(1-fraction+fraction/factor)


def reduction_stages(n):
    stages=[]
    while n>1:
        stages.append(n//2)
        n=(n+1)//2
    return stages


def roofline(peak,bandwidth,intensity):
    return min(peak,bandwidth*intensity)


def stage_bound(flops,bytes_moved,peak,bw,overhead):
    return max(flops/peak,bytes_moved/bw)+overhead
