"""Replay both conditions for each lesson. Output is computed at runtime."""
import cpu_lab as lab


def main():
    print("01 baseline", lab.weighted_score([.8,.2],[.95,.5]))
    print("01 intervention", lab.weighted_score([.5,.5],[.95,.5]))
    print("02 baseline", lab.overlap(['A','B'],['A','B']))
    print("02 intervention", lab.overlap(['A','A'],['B','B']))
    print("03 baseline", lab.f1(8,2,6))
    print("03 intervention", lab.f1(8,0,0))
    print("04 baseline", lab.pooled_ppl([.5,.25,.25,.25]))
    print("04 intervention", lab.pooled_ppl([.25,.25,.25]))
    print("05 baseline", lab.task_success([(1,1,1),(0,1,1),(1,1,0)]))
    print("05 intervention", lab.task_success([(1,1,1)]*3))
    print("06 baseline", lab.sign_p(4,0))
    print("06 intervention", lab.sign_p(2,2))
    print("07 baseline", lab.wilson_all_success_lower(10))
    print("07 intervention", lab.wilson_all_success_lower(100))
    print("08 baseline", lab.paired_delta([1,0,0,1],[1,1,0,1]))
    print("08 intervention", lab.paired_delta([1,0],[0,1]))
    print("09 baseline", lab.benchmark_mean([9,1],[10,100]))
    print("09 intervention", lab.benchmark_mean([1,1],[10,100]))
    print("10 baseline", lab.service_metrics(100,80,20,12))
    print("10 intervention", lab.service_metrics(100,60,20,12))
    print("11 baseline", lab.transitions([0,1,0,1],[1,0,1,1]))
    print("11 intervention", lab.transitions([1,0,1],[1,0,1]))
    print("12 baseline", lab.disagreements({'a':1,'b':0},{'b':1,'a':0}))
    print("12 intervention", lab.disagreements({'a':1,'b':0},{'b':0,'a':1}))
    print("13 baseline", lab.qualified_rate([1,1,1],[80,110,90],100))
    print("13 intervention", lab.qualified_rate([1,1,0],[95,95,95],100))


if __name__ == "__main__":
    main()
