# 面试参考答案

## Lesson 02

[概率与统计](02-Probability-and-Statistics.CN.md)

分母中的两项都随缺陷率改变。应对代表性样本估计各项概率，报告样本数；相关请求会降低有效样本量。

Both terms in the denominator change with prevalence. Estimate rates on representative units and report sample counts. Correlated requests reduce effective sample size.

**独立练习答案。** 180 个真报警、980 个误报警，精确率 15.52%。误报减半后为 180/670，即 26.87%。

180 true alarms and 980 false alarms give 15.52% precision. Halving false alarms yields 180/670, or 26.87%.

## Lesson 03

[数值计算](03-Numerical-Computing.CN.md)

全负无穷会产生未定义的减法。应在归一化前决定跳过、拒绝或明确定义该行。

An all-negative-infinity row gives an undefined subtraction. Decide whether to skip, reject or explicitly define that row before normalization.

**独立练习答案。** 对数和约零。空和为零，其对数惯例为负无穷；本例仅支持非空有限向量，空输入会在 max 处报错。

The log sum is approximately zero. An empty sum has log zero, conventionally negative infinity; the finite nonempty teaching function rejects it through max.

## Lesson 04

[机器学习基础](04-Machine-Learning-Fundamentals.CN.md)

请求平均会给该客户高权重。对比客户级和请求级风险，选择符合决策目标的单位。

Request averaging weights that customer heavily. Compare customer-level and request-level risk and choose the unit that matches the decision.

**独立练习答案。** 令加权残差和为零，得 (1+2+12)/4=3.75。

Set the weighted residual sum to zero; the optimum is (1+2+12)/4=3.75.

## Lesson 05

[监督与无监督学习](05-Supervised-and-Unsupervised-Learning.CN.md)

缩放特征或增加中心都可能降低距离。检查特征单位、初始化稳定性，以及可用的外部标签。

Scaling or adding centers can lower distance without improving downstream utility. Check feature units, initialization stability and external labels when available.

**独立练习答案。** 右簇变为 [8,10,100]，均值为 118/3，下一轮分配可能把原成员移向左簇。

The right cluster becomes [8,10,100] and its mean becomes 118/3. Reassigning can then move previous members left.

## Lesson 06

[泛化、偏差与方差](06-Generalization-Bias-and-Variance.CN.md)

可测优化器随机性。要研究数据生成过程带来的波动，需要重新抽取独立训练单位。

It can measure optimizer randomness. Resampling independent training units is needed to study variability due to the data-generating process.

**独立练习答案。** 均值等于真值，偏差平方为零，方差为四并贡献全部期望平方误差。

Mean equals truth, so squared bias is zero. Variance is four and accounts for all expected squared error.

## Lesson 07

[损失函数](07-Loss-Functions.CN.md)

中心二次区平滑，尾部线性区限制大残差的影响。转折阈值需采用目标变量单位。

Its quadratic center is smooth and its linear tails bound influence from large residuals. The transition threshold must use the target's units.

**独立练习答案。** 两观测间任意常数总损失均为九。平方损失最优解唯一，为 4.5。

Every constant between the observations has total loss nine. The squared-loss optimum is uniquely 4.5.

## Lesson 08

[优化与梯度下降](08-Optimization-and-Gradient-Descent.CN.md)

乘数绝对值须小于一，所以正曲率时学习率需在零与 2/a 之间。上界处迭代会振荡。

Require the magnitude of the multiplier below one, yielding 0 < rate < 2/a for positive curvature. At the upper endpoint iterates oscillate.

**独立练习答案。** 由 1−4η=−.5 得 .375。每步二次目标降为原来的四分之一。

Solve 1−4η=−.5 to obtain .375. The quadratic objective falls by a factor of four per step.

## Lesson 09

[神经网络与反向传播](09-Neural-Networks-and-Backpropagation.CN.md)

前向值相同，求导时会忽略被断开的路径。对原始共享标量做数值验证可检测到差异。

The forward value is identical, while differentiation ignores that path. A numerical check on the original shared scalar detects the discrepancy.

**独立练习答案。** 两条路径均乘以 x，梯度均为零。在该无偏置模型中此观测不能辨识 w。

Both paths contribute zero because their outputs depend multiplicatively on x. This observation cannot identify w in this bias-free model.

## Lesson 10

[深度学习架构](10-Deep-Learning-Architectures.CN.md)

填充会提供原信号之外的值。填充规则与步幅决定哪些输入平移会对应输出平移。

Padding supplies values unavailable from the signal. The padding rule and stride determine which shifted inputs yield shifted outputs.

**独立练习答案。** 每个有效层减少两个位置，十变八再变六；最终一个输出可见五个输入位置。

Each valid layer removes two positions. Ten becomes eight then six, and one final output sees five input positions.

## Lesson 11

[自动微分](11-Automatic-Differentiation.CN.md)

AD 在求值过程中应用局部求导规则。有限差分用扰动后的函数值估计斜率，需要权衡步长。

AD applies local derivative rules at evaluation time. Finite differences infer a slope from perturbed function values and require a step-size trade-off.

**独立练习答案。** 沿零方向的方向导数对任意可微函数都为零，包括梯度非零的函数。

A directional derivative along the zero direction is zero for any differentiable function, including one with a nonzero gradient.

## Lesson 12

[训练稳定性](12-Training-Stability.CN.md)

在与实际梯度单位的裁剪阈值比较前还原尺度，并单独检查非有限值。

Unscale before comparing against a clipping threshold expressed in real gradient units. Inspect nonfinite values separately.

**独立练习答案。** 两者都缩放到 [1.2,1.6]。超过阈值时，方向决定裁剪后更新。

Both normalize to [1.2,1.6]. Above the threshold the direction determines the clipped update.

## Lesson 13

[机器学习评估](13-ML-Evaluation.CN.md)

这样做会让测试集变成选择集。应在验证集冻结阈值，再用独立群组评价完整流程。

Doing so makes the test a selection set. Freeze thresholds on validation data and evaluate the complete selected procedure on independent groups.

**独立练习答案。** 请求准确率 9/12=.75；用户准确率 (1+0+0)/3。

Request accuracy is 9/12=.75; user accuracy is (1+0+0)/3.

## Lesson 14

[实现、实验与面试](14-Implementation-Experiments-and-Interview.CN.md)

冻结预处理，在配对测试单位上比较，并公开不同种子与群组间的波动。同时分析失败样例和总体指标。

Freeze preprocessing, compare on paired test units and disclose variation across seeds and groups. Inspect failures alongside the aggregate.

**独立练习答案。** 拟合常数增加十，残差和 MSE 均不变，可作为集成测试不变量。

The fitted constant increases by ten; residuals and MSE remain unchanged. This gives an integration-test invariant.
