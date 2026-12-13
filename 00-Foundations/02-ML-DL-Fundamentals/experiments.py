"""Replay both conditions for each lesson. Output is computed at runtime."""
import cpu_lab as lab


def main():
    print("02 baseline", lab.posterior(.01,.9,.1))
    print("02 intervention", lab.posterior(.5,.9,.1))
    print("03 baseline", lab.logsumexp([1000,1000]))
    print("03 intervention", lab.logsumexp([-1000,-1000])+1000)
    print("04 baseline", lab.constant_risk([1,2,6]))
    print("04 intervention", lab.constant_risk([1,2,60]))
    print("05 baseline", lab.clustering_loss([0,2,8,10],[1,9]))
    print("05 intervention", lab.clustering_loss([0,2,8,10],[0,10]))
    print("06 baseline", lab.bias_variance([2,4],4))
    print("06 intervention", lab.bias_variance([3,3],4))
    print("07 baseline", lab.absolute_loss([0,0,9],3))
    print("07 intervention", lab.absolute_loss([0,0,9],0))
    print("08 baseline", lab.descent(1,4,.6,2))
    print("08 intervention", lab.descent(1,4,.5,2))
    print("09 baseline", lab.shared_derivative(3,2))
    print("09 intervention", lab.shared_derivative(-3,2))
    print("10 baseline", lab.correlate(lab.correlate([1,3,6,10],[-1,1]),[-1,1]))
    print("10 intervention", lab.correlate([11,13,16,20],[-1,1]))
    print("11 baseline", lab.dual_product(lab.dual_product((3,1),(3,1)),(3,1)))
    print("11 intervention", lab.dual_product(lab.dual_product((3,2),(3,2)),(3,2)))
    print("12 baseline", lab.clip_gradient([3,4],2))
    print("12 intervention", lab.clip_gradient([0,0],2))
    print("13 baseline", lab.user_accuracy([[1]*9,[0]]))
    print("13 intervention", lab.user_accuracy([[1],[0]]))
    print("14 baseline", lab.evaluate_constant([1,2,3],[3,5]))
    print("14 intervention", lab.evaluate_constant([3,5],[3,5]))


if __name__ == "__main__":
    main()
