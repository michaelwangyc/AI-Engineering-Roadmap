"""Chapter reference calculations. Python 3.10+ standard library."""
import math
import statistics
import itertools


def weighted_score(shares,scores):
    return sum(p*x for p,x in zip(shares,scores))


def overlap(train_groups,test_groups):
    return len(set(train_groups).intersection(test_groups))


def f1(tp,fp,fn):
    denominator=2*tp+fp+fn
    return 2*tp/denominator if denominator else math.nan


def pooled_ppl(probabilities):
    return math.exp(statistics.mean(-math.log(p) for p in probabilities))


def task_success(rows):
    return statistics.mean(all(row) for row in rows)


def sign_p(wins,losses):
    n=wins+losses
    return sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(wins-losses))/2**n


def wilson_all_success_lower(n,z=1.96):
    return n/(n+z*z)


def paired_delta(a,b):
    return statistics.mean(y-x for x,y in zip(a,b,strict=True))


def benchmark_mean(counts,means):
    return sum(n*m for n,m in zip(counts,means))/sum(counts)


def service_metrics(total,qualified,seconds,cost):
    return total/seconds,qualified/seconds,cost/qualified


def transitions(before,after):
    pairs=list(zip(before,after,strict=True))
    return pairs.count((0,1)),pairs.count((1,0))


def disagreements(first,second):
    if first.keys()!=second.keys():
        raise ValueError('task sets differ')
    return sum(value!=second[key] for key,value in first.items())


def qualified_rate(correct,latencies,deadline):
    return statistics.mean(ok and t<=deadline for ok,t in zip(correct,latencies,strict=True))
