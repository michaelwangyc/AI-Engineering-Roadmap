# AI 线性代数（Linear Algebra）

[English](01-Linear-Algebra.md) · [章节目录](README.CN.md) · [上一基础章](../01-LLM-Fundamentals/README.CN.md) · [02 →](02-Probability-and-Statistics.CN.md)

## 概览与动机

延迟模型可以根据输入长度估算运行时间。解释模型系数前，先问一个实验设计问题：这些测量能否区分固定启动开销和每单位输入的额外开销？这个问题把矩阵乘法、秩（rank）、投影（projection）和条件性联系起来。先修知识为点积与初等导数，可通过[嵌入查表](../01-LLM-Fundamentals/03-Embedding.CN.md)复习矩阵运算。

## 学习目标与顺序

先依据输入形状推导预测器，再手算最小二乘拟合（least squares），检查残差，最后解释复制特征后哪些参数仍可由数据确定。

## 用向量表示测量

设计矩阵（design matrix）的每行代表一次测量。三次观测、两个特征组成三行两列的矩阵，乘以含两个系数的向量后，得到三个预测值。从行看，每个预测值为该行与参数的点积；从列看，整组预测是观测空间中两个列向量的线性组合。后一种视角解释了为什么某些目标无法被精确预测。

## 拟合直线并验证

第一列恒为一，第二列是以千 token 计的输入长度。假设观测时间为 1、2、4 毫秒。截距单位是毫秒，斜率单位是毫秒每千 token。

```math
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},\quad y=\begin{bmatrix}1\\2\\4\end{bmatrix},\quad r=y-Xw.
```

将目标设为残差平方和的一半。改变第 j 个系数时，第 i 个预测值的改变量与特征 Xᵢⱼ 成正比。将该变化乘负残差并求和即可得到导数。令两个偏导数等于零，得到正规方程（normal equations）。

```math
L=\tfrac12 r^\top r,\quad \nabla_w L=-X^\top r,\quad
\begin{bmatrix}3&3\\3&5\end{bmatrix}w=\begin{bmatrix}7\\10\end{bmatrix}.
```

用第二个方程减去第一个，得斜率 3/2。代回得截距 5/6。残差为 [1/6, −1/3, 1/6]，它与矩阵任一列的点积均为零。因此拟合向量是目标向量在列空间（column space）上的正交投影。残差平方和为 1/6 平方毫秒。

## 秩、条件性与实现

用第一列的副本替换第二列，所有预测就都等于两个系数之和。最佳常数为均值 7/3，有无穷多组系数能达到它。欧氏范数最小的解将总和平分。若两列仅仅相近而非完全相同，小的测量扰动也可能使系数显著变化。对于满列秩矩阵，最大与最小奇异值（singular value）的比值可刻画这种敏感程度。

阅读 [NumPy 实验](linear_algebra.py)。实现直接求最小二乘解；显式建立正规方程会将谱条件数（spectral condition number）平方。在本目录用 Python 和 NumPy 运行：

```bash
python -m unittest -v test_linear_algebra
python linear_algebra.py
```

满秩拟合的实测残差平方和为 0.166667。复制特征后数值秩降为一，残差平方和升至 4.666667。这个受控实验衡量三个观测上的拟合效果；评估新长度上的预测能力需要留出测量。

## 小结、练习与英文面试

矩阵乘法将参数映射为预测，投影刻画最优拟合，秩决定解是否唯一，奇异值揭示敏感性。把最后一个观测时间从 4 改为 5，先推导新斜率再运行代码。把长度特征乘 1000，预测哪些量保持原值。

**Interview.** Two solvers predict identical runtimes but return different coefficients. Under which rank condition is this possible for exact least-squares minimizers? How would you distinguish non-identifiability from numerical error? [参考答案](Linear-Algebra-Answers.md)

[NumPy 最小二乘官方文档](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
