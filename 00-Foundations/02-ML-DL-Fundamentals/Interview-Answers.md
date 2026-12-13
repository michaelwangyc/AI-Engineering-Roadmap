# Interview answers

## Lesson 02

[Probability and Statistics](02-Probability-and-Statistics.md)

Both terms in the denominator change with prevalence. Estimate rates on representative units and report sample counts. Correlated requests reduce effective sample size.

**Exercise answer.** 180 true alarms and 980 false alarms give 15.52% precision. Halving false alarms yields 180/670, or 26.87%.

## Lesson 03

[Numerical Computing](03-Numerical-Computing.md)

An all-negative-infinity row gives an undefined subtraction. Decide whether to skip, reject or explicitly define that row before normalization.

**Exercise answer.** The log sum is approximately zero. An empty sum has log zero, conventionally negative infinity; the finite nonempty teaching function rejects it through max.

## Lesson 04

[Machine Learning Fundamentals](04-Machine-Learning-Fundamentals.md)

Request averaging weights that customer heavily. Compare customer-level and request-level risk and choose the unit that matches the decision.

**Exercise answer.** Set the weighted residual sum to zero; the optimum is (1+2+12)/4=3.75.

## Lesson 05

[Supervised and Unsupervised Learning](05-Supervised-and-Unsupervised-Learning.md)

Scaling or adding centers can lower distance without improving downstream utility. Check feature units, initialization stability and external labels when available.

**Exercise answer.** The right cluster becomes [8,10,100] and its mean becomes 118/3. Reassigning can then move previous members left.

## Lesson 06

[Generalization Bias and Variance](06-Generalization-Bias-and-Variance.md)

It can measure optimizer randomness. Resampling independent training units is needed to study variability due to the data-generating process.

**Exercise answer.** Mean equals truth, so squared bias is zero. Variance is four and accounts for all expected squared error.

## Lesson 07

[Loss Functions](07-Loss-Functions.md)

Its quadratic center is smooth and its linear tails bound influence from large residuals. The transition threshold must use the target's units.

**Exercise answer.** Every constant between the observations has total loss nine. The squared-loss optimum is uniquely 4.5.

## Lesson 08

[Optimization and Gradient Descent](08-Optimization-and-Gradient-Descent.md)

Require the magnitude of the multiplier below one, yielding 0 < rate < 2/a for positive curvature. At the upper endpoint iterates oscillate.

**Exercise answer.** Solve 1−4η=−.5 to obtain .375. The quadratic objective falls by a factor of four per step.

## Lesson 09

[Neural Networks and Backpropagation](09-Neural-Networks-and-Backpropagation.md)

The forward value is identical, while differentiation ignores that path. A numerical check on the original shared scalar detects the discrepancy.

**Exercise answer.** Both paths contribute zero because their outputs depend multiplicatively on x. This observation cannot identify w in this bias-free model.

## Lesson 10

[Deep Learning Architectures](10-Deep-Learning-Architectures.md)

Padding supplies values unavailable from the signal. The padding rule and stride determine which shifted inputs yield shifted outputs.

**Exercise answer.** Each valid layer removes two positions. Ten becomes eight then six, and one final output sees five input positions.

## Lesson 11

[Automatic Differentiation](11-Automatic-Differentiation.md)

AD applies local derivative rules at evaluation time. Finite differences infer a slope from perturbed function values and require a step-size trade-off.

**Exercise answer.** A directional derivative along the zero direction is zero for any differentiable function, including one with a nonzero gradient.

## Lesson 12

[Training Stability](12-Training-Stability.md)

Unscale before comparing against a clipping threshold expressed in real gradient units. Inspect nonfinite values separately.

**Exercise answer.** Both normalize to [1.2,1.6]. Above the threshold the direction determines the clipped update.

## Lesson 13

[ML Evaluation](13-ML-Evaluation.md)

Doing so makes the test a selection set. Freeze thresholds on validation data and evaluate the complete selected procedure on independent groups.

**Exercise answer.** Request accuracy is 9/12=.75; user accuracy is (1+0+0)/3.

## Lesson 14

[Implementation Experiments and Interview](14-Implementation-Experiments-and-Interview.md)

Freeze preprocessing, compare on paired test units and disclose variation across seeds and groups. Inspect failures alongside the aggregate.

**Exercise answer.** The fitted constant increases by ten; residuals and MSE remain unchanged. This gives an integration-test invariant.
