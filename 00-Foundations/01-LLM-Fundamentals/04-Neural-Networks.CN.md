# 第 04 课 — 神经网络与前向传播（Neural Networks & Forward Propagation）

[English](04-Neural-Networks.md) | [简体中文](04-Neural-Networks.CN.md)

[目录](README.CN.md) · [← 03](03-Embedding.CN.md) · [05 →](05-Self-Attention.CN.md)

## 概览（Overview）

上一课得到向量，但还缺少加工向量的机制。本课从仿射变换和非线性函数出发，讲解前向传播、损失、梯度更新，并连接 Transformer 的逐位置前馈网络。

## 为什么要学与学习目标（Motivation & Learning Objectives）

只堆叠线性变换无法表达一般非线性函数。要理解 Transformer，就需要同时看懂形状变化和训练信号。学完后应能手算神经元和小型 MLP、用链式法则推导梯度、区分训练与推理，并解释 FFN 为何改变特征却不直接跨位置传递信息。

## 课程提纲（Lesson Outline）

1. 神经元与仿射层；2. 非线性激活；3. MLP 前向计算及形状；4. 损失与反向传播；5. 优化和稳定性；6. Transformer FFN 实践。

## 详细课程（Detailed Lesson）

### 1. 神经元如何加权计算

对行向量 $`x=[x_1,x_2]`$，权重 $`w=[w_1,w_2]`$ 和偏置 b，一个神经元先计算 $`z=x_1w_1+x_2w_2+b`$。若 x=[2,−1]、w=[.5,−1]、b=.1，$`z=1+1+0.1=2.1`$。一层有 m 个神经元就对相同输入应用 m 组权重。以行向量记号表示，$`X\in\mathbb{R}^{T\times d}`$、$`W\in\mathbb{R}^{d\times m}`$、$`b\in\mathbb{R}^{1\times m}`$，$`Z=XW+b\in\mathbb{R}^{T\times m}`$。广播（broadcasting）将偏置加到每一行。不同 token 位置使用同一组参数。PyTorch 的 nn.Linear.weight 存储形状为 [m,d]，计算时乘其转置。

### 2. 为什么必须有非线性？

设 $`f(x)=xW_1+b_1`$，再接 $`g(y)=yW_2+b_2`$。代入得 $`g(f(x))=x(W_1W_2)+(b_1W_2+b_2)`$，仍是一个仿射变换（affine transformation）。堆叠线性层本身无法突破这一限制，非线性激活函数打破了这种等价性。$`\operatorname{ReLU}(z)=\max(0,z)`$，$`\sigma(z)=\frac{1}{1+e^{-z}}`$，$`\operatorname{SiLU}(z)=z\sigma(z)`$，$`\operatorname{GELU}(z)=z\Phi(z)`$，其中 Φ 是标准正态分布累积分布函数。ReLU 在负半轴梯度为零且有尖点；sigmoid 在绝对值很大时饱和；SiLU 和 GELU 更平滑，现代网络常用。当 $`z=-1`$ 时，ReLU=0、sigmoid≈.269、SiLU≈−.269。它们不能随意互换，否则模型函数和检查点兼容性会改变。

### 3. 完整前向传播（Forward Propagation）

设 x=[2,−1]、$`W_1=\begin{bmatrix}1&0\\0&1\end{bmatrix}`$、$`b_1=[-1,0]`$、$`W_2=\begin{bmatrix}3\\2\end{bmatrix}`$。首先 $`z=xW_1+b_1=[1,-1]`$，然后 $`h=\operatorname{ReLU}(z)=[1,0]`$，最终 $`y=hW_2=3`$。假设目标 $`t=1`$，损失 $`L=\frac{1}{2}(y-t)^2=2`$。损失函数（loss function）将预测误差量化为一个标量。语言模型通常使用目标 token ID 和交叉熵，而非这里的回归损失，但链式法则一样适用。

### 4. 手算反向传播（Backpropagation）

由 $`L=\frac{1}{2}(y-t)^2`$ 得 $`\frac{\partial L}{\partial y}=y-t=2`$。由于 $`y=3h_1+2h_2`$，$`\frac{\partial L}{\partial h}=[6,4]`$。ReLU 在 $`z>0`$ 时导数为 1，$`z<0`$ 时为 0（零点由实现选择约定），故 $`\frac{\partial L}{\partial z}=[6,0]`$。输出权重梯度为 $`\frac{\partial L}{\partial W_2}=h^\top(2)=\begin{bmatrix}2\\0\end{bmatrix}`$。第一层权重梯度是外积 $`x^\top\frac{\partial L}{\partial z}`$，即 $`\begin{bmatrix}12&0\\-6&0\end{bmatrix}`$；偏置梯度为 [6,0]。批次中的贡献根据损失的 reduction 求和或平均。这些梯度均来自原来的前向计算；应先求完梯度再更新参数，而不是更新一个权重后重新计算下一个梯度。

用学习率 .01 的 SGD 更新，W₂ 变为 $`\begin{bmatrix}2.98\\2\end{bmatrix}`$，W₁ 变为 $`\begin{bmatrix}0.88&0\\0.06&1\end{bmatrix}`$，b₁ 变为 [−1.06,0]。新的第一个激活前值为 .64，预测为 $`0.64\times2.98=1.9072`$，损失约 .4115。学习率过大并不保证损失下降。可以用中心有限差分（finite difference）$`\frac{L(w+\varepsilon)-L(w-\varepsilon)}{2\varepsilon}`$ 在非尖点附近核对权重导数。

### 5. 优化与训练稳定性

梯度下降更新为 $`\theta\leftarrow\theta-\eta\nabla_\theta L`$，小批量随机梯度下降（mini-batch SGD）近似整个数据集梯度。Momentum 平滑连续梯度；Adam 保存梯度及梯度平方的指数滑动平均，并作偏差校正；AdamW 将权重衰减与基于梯度的更新解耦。学习率过大可能发散，过小则进步缓慢。深层网络沿路径相乘雅可比矩阵，可能产生梯度消失或爆炸。残差连接、归一化、初始化、梯度裁剪分别有助于稳定不同环节，但梯度裁剪不能替代对错误标签、掩码和数值问题的排查。

训练通常需要保存反向传播的中间激活、梯度和优化器状态。推理使用固定权重执行前向计算，无需跟踪梯度。eval 模式与 no_grad 不同：前者切换 dropout 等层的行为，后者关闭自动求导记录。需要时同时使用。

### 6. Transformer 为什么有 FFN？

输入 $`[B,T,d]`$ 经双矩阵 FFN 升维至 $`[B,T,m]`$，逐元素激活，再降维为 $`[B,T,d]`$。若 $`d=768`$、$`m=3072`$，不计偏置，两个矩阵共有 $`2\times768\times3072=4{,}718{,}592`$ 个权重。FFN 在位置之间共享参数，却不直接混合不同 token 的数据。Attention 跨位置融合上下文，FFN 对每一个上下文向量执行非线性变换。现代门控 FFN 在第 07 课详解。

### 7. 综合实践

用 NumPy 实现上面的前向例子，对 W₁、W₂ 做数值梯度验证，再用 float64 PyTorch autograd 对照。用非方形矩阵测试以发现误转置。对多 token FFN 输入只扰动一个位置，验证其他行输出不变。然后定位 fundamentals.py 中的 mlp 和 Block，比较教学 ReLU 网络与门控 SiLU 实现。


## 原理

线性层（linear layer）对每个 token 应用同一仿射映射（affine map）。前馈网络（feed-forward network，FFN）由升维、逐元素非线性和降维组成。它在每个 token 内混合通道，注意力则跨 token 传递信息。训练保留反向传播需要的中间结果，推理可以关闭梯度跟踪。

## 数学与手算

令 $`x`$ 为输入行向量、$`w`$ 为权重、$`b`$ 为偏置。单神经元的仿射变换：

```math
z=\sum_{i=1}^{d}x_iw_i+b=2(0.5)+(-1)(-1)+0.1=2.1
```

对 $`T`$ 个位置、$`m`$ 个输出通道，矩阵形式为：

```math
\begin{aligned}
Z&=XW+\mathbf{1}_T b,\\
X&\in\mathbb{R}^{T\times d},\quad W\in\mathbb{R}^{d\times m},\\
b&\in\mathbb{R}^{1\times m},\quad Z\in\mathbb{R}^{T\times m}.
\end{aligned}
```

堆叠仿射变换仍然是仿射变换，故需要非线性：

```math
\begin{aligned}f(x)&=xW_1+b_1,\\g(y)&=yW_2+b_2,\\g(f(x))&=x(W_1W_2)+(b_1W_2+b_2).\end{aligned}
```



```math
\begin{aligned}\operatorname{ReLU}(z)&=\max(0,z),\\\sigma(z)&=\frac{1}{1+e^{-z}},\\\operatorname{SiLU}(z)&=z\sigma(z),\\\operatorname{GELU}(z)&=z\Phi(z).\end{aligned}
```

其中 $`\Phi`$ 是标准正态分布的累积分布函数。下面完整推导正文中的两层网络。

```math
x=\begin{bmatrix}2&-1\end{bmatrix},\quad W_1=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad b_1=\begin{bmatrix}-1&0\end{bmatrix},\quad W_2=\begin{bmatrix}3\\2\end{bmatrix}
```



```math
\begin{aligned}z&=xW_1+b_1=[1,-1],\\h&=\operatorname{ReLU}(z)=[1,0],\\y&=hW_2=3,\\L&=\tfrac{1}{2}(y-t)^2=\tfrac{1}{2}(3-1)^2=2.\end{aligned}
```

反向传播按链式法则逐层进行，目标 $`t=1`$：

```math
\begin{aligned}\frac{\partial L}{\partial y}&=y-t=2,\\\frac{\partial L}{\partial h}&=\frac{\partial L}{\partial y}W_2^\top=[6,4],\\\frac{\partial L}{\partial z}&=\frac{\partial L}{\partial h}\odot\mathbf{1}[z>0]=[6,4]\odot[1,0]=[6,0].\end{aligned}
```

参数梯度由外积得到：

```math
\begin{aligned}\frac{\partial L}{\partial W_2}&=h^\top\frac{\partial L}{\partial y}=\begin{bmatrix}2\\0\end{bmatrix},\\\frac{\partial L}{\partial W_1}&=x^\top\frac{\partial L}{\partial z}=\begin{bmatrix}2\\-1\end{bmatrix}\begin{bmatrix}6&0\end{bmatrix}=\begin{bmatrix}12&0\\-6&0\end{bmatrix},\\\frac{\partial L}{\partial b_1}&=[6,0].\end{aligned}
```

用学习率 $`\eta=0.01`$，同时更新全部参数：

```math
\begin{aligned}\theta'&=\theta-\eta\nabla_\theta L,\\W_1'&=\begin{bmatrix}0.88&0\\0.06&1\end{bmatrix},\quad b_1'=[-1.06,0],\quad W_2'=\begin{bmatrix}2.98\\2\end{bmatrix},\\z'&=[0.64,-1],\qquad y'=0.64(2.98)=1.9072,\\L'&=\tfrac{1}{2}(1.9072-1)^2=0.41150592.\end{aligned}
```

用有限差分验证某个标量权重 $`w`$ 的梯度（避开 ReLU 尖点）：

```math
\frac{\partial L}{\partial w}\approx\frac{L(w+\varepsilon)-L(w-\varepsilon)}{2\varepsilon}
```

Transformer 的逐位置 FFN 形状与参数量（省略偏置）：

```math
\underbrace{X}_{B\times T\times d}\ \longrightarrow\ \underbrace{A}_{B\times T\times m}\ \longrightarrow\ \operatorname{ReLU}(A)\ \longrightarrow\ \underbrace{Y}_{B\times T\times d}
```



```math
N_{\mathrm{FFN}}=2dm=2\times768\times3072=4{,}718{,}592.
```



## 工程实践

PyTorch Linear 以 [out,in] 存储权重，计算时乘其转置。追踪维度，并微扰一个激活通道的权重，用有限差分（finite differences）验证梯度。增大 FFN 宽度会增加激活内存和矩阵乘法开销。比较时固定批量、序列长度和数据类型。

阅读共享实现中的 `mlp`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## 课程总结（Summary）

仿射变换负责特征组合，激活函数提供非线性，损失产生训练信号，链式法则将梯度传到权重。Transformer 的 FFN 逐位置变换，Attention 则负责跨位置的信息聚合。

## 面试题

1. FFN 为什么需要激活函数？矩阵恰好为方阵时，你如何发现误用转置？

[参考答案](Interview-Answers.CN.md#lesson-04)

## 一手参考资料

- [Backpropagation paper](https://doi.org/10.1038/323533a0)
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
