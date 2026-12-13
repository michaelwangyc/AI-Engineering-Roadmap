"""Chapter reference calculations. Python 3.10+ standard library."""
import math
import statistics
import itertools


def posterior(prior, sensitivity, false_alarm):
    positive = prior * sensitivity
    return positive / (positive + (1-prior)*false_alarm)


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x-m) for x in xs))


def constant_risk(ys):
    center = statistics.mean(ys)
    return statistics.mean((y-center)**2 for y in ys)


def clustering_loss(xs, centers):
    return sum(min((x-c)**2 for c in centers) for x in xs)


def bias_variance(predictions, truth):
    return (statistics.mean(predictions)-truth)**2 + statistics.pvariance(predictions)


def absolute_loss(values, estimate):
    return sum(abs(y-estimate) for y in values)


def descent(w, curvature, rate, steps):
    for _ in range(steps):
        w -= rate*curvature*w
    return w


def shared_derivative(w,x,h=.0001):
    def forward(v):
        return v*(v*x)
    return (forward(w+h)-forward(w-h))/(2*h)


def correlate(xs, weights):
    return [sum(a*b for a,b in zip(xs[i:],weights)) for i in range(len(xs)-len(weights)+1)]


def dual_product(a,b):
    x,dx=a
    y,dy=b
    return x*y, x*dy+y*dx


def clip_gradient(g,limit):
    norm=math.hypot(*g)
    scale=min(1,limit/norm) if norm else 1
    return [x*scale for x in g]


def user_accuracy(groups):
    return statistics.mean(statistics.mean(values) for values in groups)


def evaluate_constant(train,test):
    prediction=statistics.mean(train)
    return statistics.mean((y-prediction)**2 for y in test)
