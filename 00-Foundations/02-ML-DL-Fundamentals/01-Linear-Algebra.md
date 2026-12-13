# Linear algebra for AI

[简体中文](01-Linear-Algebra.CN.md) · [Chapter index](README.md) · [Previous foundation](../01-LLM-Fundamentals/README.md) · [02 →](02-Probability-and-Statistics.md)

## Overview and motivation

A latency model can estimate runtime from input length. Before trusting its coefficients, ask whether the measurements distinguish a fixed startup cost from the extra cost per input unit. This question leads from matrix multiplication to rank, projection and conditioning. Review the [embedding lookup](../01-LLM-Fundamentals/03-Embedding.md) for a familiar matrix operation. You will need dot products and elementary derivatives.

## Objectives and route

First derive a predictor from the shapes of its inputs. Then compute a least-squares fit by hand, check its residual, and explain what the data identify after duplicating a feature.

## Represent measurements as vectors

Place one measurement in each row of a design matrix. With three observations and two features, multiplying a 3-by-2 matrix by a two-entry coefficient vector produces three predictions. Each row takes a dot product with the coefficients. Viewed by columns, the same product is a linear combination of two vectors in observation space. This second interpretation explains why some targets can never be predicted exactly.

## Fit a line and check the result

Let the first feature be one and the second be input size in thousands of tokens. Suppose observed times are 1, 2 and 4 milliseconds. The intercept has units of milliseconds and the slope has units of milliseconds per thousand tokens.

```math
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},\quad y=\begin{bmatrix}1\\2\\4\end{bmatrix},\quad r=y-Xw.
```

Minimize half the sum of squared residuals. Varying coefficient j changes prediction i in proportion to feature value Xᵢⱼ. Multiplying that change by the residual and summing gives the derivative. Setting both derivatives to zero yields two equations.

```math
L=\tfrac12 r^\top r,\quad \nabla_w L=-X^\top r,\quad
\begin{bmatrix}3&3\\3&5\end{bmatrix}w=\begin{bmatrix}7\\10\end{bmatrix}.
```

Subtract the first equation from the second to obtain slope 3/2. Substitution gives intercept 5/6. The residual is [1/6, −1/3, 1/6]. Its dot product with either column vanishes. The fitted vector is therefore the orthogonal projection of the target onto the column space. The squared error is 1/6 square milliseconds.

## Rank, conditioning and implementation

Duplicate the first column in place of the second. Every prediction now equals the sum of the two coefficients. The best constant is the mean 7/3, and infinitely many pairs achieve it. The minimum-Euclidean-norm solution divides the sum equally. If two columns are merely close, a small perturbation in measurements can change coefficients substantially. The ratio of largest to smallest singular value quantifies this sensitivity for a full-column-rank design.

Read [the NumPy lab](linear_algebra.py). It solves directly with least squares. Explicitly solving the normal equations squares the spectral condition number. Run the following from this directory with Python and NumPy.

```bash
python -m unittest -v test_linear_algebra
python linear_algebra.py
```

The full-rank fit produced squared error 0.166667. Duplicating the feature reduced numerical rank to one and raised squared error to 4.666667. This controlled example measures fit on three observations. Predictive performance on new lengths requires held-out measurements.

## Summary, exercises and interview

Matrix products map parameters to predictions. Projection characterizes the best fit, rank determines uniqueness, and singular values reveal sensitivity. Change the final measured time from 4 to 5 and derive the new slope before running the code. Multiply the size feature by 1000 and predict which quantities retain their values.

**Interview.** Two solvers predict identical runtimes but return different coefficients. Under which rank condition is this possible for exact least-squares minimizers? How would you distinguish non-identifiability from numerical error? [Answer](Linear-Algebra-Answers.md)

[NumPy least-squares documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
