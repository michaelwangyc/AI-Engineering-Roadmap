# Linear algebra interview answer

[English lesson](01-Linear-Algebra.md) · [中文教材](01-Linear-Algebra.CN.md)

A nonzero coefficient difference with identical predictions belongs to the null space of the design. Such a vector exists exactly when the design lacks full column rank. Inspect the singular spectrum and rank tolerance, check the norm of the design times the difference, and confirm residual orthogonality. Refit a rescaled design with a stable solver to investigate finite-precision effects.

预测相同而系数差非零，说明差向量属于设计矩阵的零空间（null space）。存在这样的向量等价于矩阵不满列秩。检查奇异值谱与秩阈值，计算矩阵乘差向量的范数，并确认残差正交。可以缩放特征、改用稳定求解器复算，以识别有限精度误差。
