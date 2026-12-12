# 第 03 课 — 嵌入向量（Embedding）

[English](03-Embedding.md) | [简体中文](03-Embedding.CN.md)

[目录](README.CN.md) · [← 02](02-Tokenization.CN.md) · [04 →](04-Neural-Networks.CN.md)

## 概览（Overview）

第 02 课将文字转换成 Token ID，本课把 ID 转换成可学习的向量，并解释这些向量的特征从哪里来。我们还会区分输入词元嵌入、上下文隐藏状态和用于检索的文本嵌入。

## 为什么要学（Motivation）

所有 Transformer 都从数值表示开始。如果不懂 Embedding，就无法正确理解张量形状、模型训练、权重共享和语义检索。Token ID 只是地址，把它当作普通数值特征会引入任意的大小关系。

## 学习目标与课程概述（Learning Objectives & Outline）

1. 比较整数编码、独热编码和稠密表示，理解为何需要嵌入。
2. 推导嵌入查表和批处理张量形状。
3. 跟踪梯度如何更新嵌入矩阵，理解相似性如何形成。
4. 区分上下文状态、句子嵌入及输出权重共享。
5. 实现、测试查表，并计算内存开销。

## 详细课程（Detailed Lesson）

### 1. 为什么需要向量？

假设玩具词表为 {cat:0, dog:1, car:2}。cat 与 car 的整数差是 2，但这并不意味着它们语义距离为 2。如果使用独热向量（one-hot vector），cat=[1,0,0]、dog=[0,1,0]、car=[0,0,1]，任意两个不同词的向量均正交。独热向量可以准确标识符号，却非常稀疏，本身没有学习到的语义相似性。稠密分布式表示（dense distributed representation）用多个可训练实数表示每个符号。这些维度不一定各自具有可解释的语义。

### 2. 什么是嵌入矩阵？

假设词表大小 $`V=3`$、模型宽度 $`d=2`$，嵌入矩阵 $`E=\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix}`$。每一行对应一个词表项，每一列对应一个学习得到的特征。输入 ids=[2,0,2] 时，查表得到 $`X=\begin{bmatrix}0&4\\1&2\\0&4\end{bmatrix}`$。完整词表形状为 $`[V,d]`$，当前序列形状为 $`[T,d]=[3,2]`$。若批次包含两条各有三个 token 的序列，则 ids 形状为 $`[B,T]=[2,3]`$，X 为 [2,3,2]。批大小和序列长度属于输入维度，不是模型参数。同一 ID 重复出现时，始终复用同一行。

[2,0,2] 对应的独热矩阵是 $`\begin{bmatrix}0&0&1\\1&0&0\\0&0&1\end{bmatrix}`$，乘以 E 得到完全相同的结果。实际实现使用查表（gather）而非分配巨大的独热矩阵。如果 V=50,000、d=768，E 包含 38,400,000 个参数。FP16 下占 76.8 MB（十进制），训练还需要梯度和可能的优化器状态。

### 3. Embedding 是如何学习的？

随机初始化的嵌入矩阵并不是预先存好含义的词典。它属于可微模型，模型预测决定损失，梯度通过后续网络传回被选中的行。为了单独理解更新机制，假设某个二维嵌入 e 的损失为 $`L=\frac{1}{2}\|e-r\|_2^2`$，目标向量 r=[1,0]，初始 e=[0.2,0.4]。对 e 求导得 $`e-r=[-0.8,0.4]`$，学习率为 .1 时梯度下降更新为 $`e'=[0.28,0.36]`$。这个目标只是教学示例；真实 LLM 使用下一 token 的交叉熵（cross-entropy），梯度通过所有网络层传回来。

同一个 ID 出现两次并收到梯度 [1,0] 与 [2,3]，其行梯度为 [3,3]，不是平均值，除非损失归一化已经影响梯度。未选中的行不会从输入查表本身收到梯度；若共享输出权重，输出投影还可能向其他行传播梯度。权重衰减等优化器行为也可能改变未被查到的参数。

### 4. 向量为什么可能学到语义？

出现在相似上下文中的词可能收到相似的预测信号。Word2Vec 将这个想法显式建模：连续词袋（CBOW）用邻近词预测中心词，跳字模型（skip-gram）用中心词预测邻近词。负采样（negative sampling）训练二分类目标，区分真实词-上下文对与采样的负例。令分数 $`s=v^\top u`$，正例损失为 $`-\ln\sigma(s)`$，负例损失为 $`-\ln\sigma(-s)`$。正例分数 2、负例分数 −1 时，两项损失约为 .127 和 .313。优化鼓励模型区分真实与负例，并不保证每个坐标都能被人解释。GPT 则将输入嵌入和整个下一 token 预测网络联合训练，不需要先用 Word2Vec 预处理。

### 5. 相似度与静态嵌入的局限性

余弦相似度（cosine similarity）是 $`\frac{a^\top b}{\|a\|_2\|b\|_2}`$，要求两个向量非零。取 a=[1,0]、b=[2,1]、c=[−1,0]，$`\operatorname{cosim}(a,b)=2/\sqrt{5}\approx0.894`$，$`\operatorname{cosim}(a,c)=-1`$。点积（dot product）还受长度影响：将 b 乘以 10 会改变点积而不改变余弦相似度。这些只是数学比较，不能证明任意模型的原始 token 行适合做语义检索。

如果两处 bank 对应相同 ID，初始嵌入相同，但后续隐藏状态（hidden state）可能不同。Decoder-only 模型在当前位置可以使用前文，不能使用未来文字。因此 river bank 与 investment bank 可形成不同表示。句子嵌入模型（sentence embedding model）将整段文本转换成固定宽度向量，通常需要池化及针对检索的训练目标。简单平均 GPT 的输入嵌入不等于使用训练好的检索模型；后续检索章节会深化这一点。

### 6. 权重共享（Weight Tying）

输入表 E 形状为 $`[V,d]`$，如果输出层共享其权重，隐藏行 $`h\in\mathbb{R}^{1\times d}`$ 通过 $`hE^\top`$ 计算词表 logits:[1,V]。相较于独立输出矩阵，可省去 $`Vd`$ 个参数，但仍需执行矩阵乘法和产生词表大小的输出。两个方向的梯度也会共同更新参数。并非所有模型都共享权重。

### 7. 动手验证

先用 NumPy 实现查表，并与独热矩阵乘法对比。再用 torch.nn.Embedding 输入重复 ID，将输出求和、调用 backward，观察 weight.grad。ids=[2,0,2] 时各行梯度为 [1,1]、[0,0]、[2,2]，先自行预测再验证。阅读 fundamentals.py 中的 TinyLM.tokens 与 TinyLM.head，验证它们是否共享存储，而不仅是数值相等。修改一个 ID，观察哪一个初始向量改变。不要将随机小模型的向量近邻当作语义评估结果。


## 原理

token ID 是地址。学习得到的嵌入（embedding）把地址映射到特征向量；上下文隐藏状态（contextual hidden states）由后续注意力和非线性变换形成。输入表 E 的形状是 $`[V,d]`$，其中 V 为词表大小，d 为模型宽度。形状 [B,T] 的 ID 变成 $`[B,T,d]`$。同一 ID 多次出现时，在位置和上下文计算前均查到同一行。

## 数学与手算

以下采用行向量约定；批次与位置求和使用从 1 开始的下标，Token ID（词表行编号）从 0 开始。$`V`$ 是词表大小，$`d`$ 是嵌入宽度，$`T`$ 是序列长度，$`B`$ 是批大小。

```math
\begin{aligned}
E&\in\mathbb{R}^{V\times d},\\
I&\in\{0,\ldots,V-1\}^{B\times T},\\
X_{b,t,:}&=E_{I_{b,t},:}.
\end{aligned}
```

因此 $`X\in\mathbb{R}^{B\times T\times d}`$。单序列例子（省略批维度）：

```math
E=\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix},\qquad I=[2,0,2]
```

用独热矩阵 $`O`$ 选择对应的行，等价于查表：

```math
X=OE=\underbrace{\begin{bmatrix}0&0&1\\1&0&0\\0&0&1\end{bmatrix}}_{3\times3}\underbrace{\begin{bmatrix}1&2\\-1&3\\0&4\end{bmatrix}}_{3\times2}=\underbrace{\begin{bmatrix}0&4\\1&2\\0&4\end{bmatrix}}_{3\times2}
```

查表反向传播时，所有使用同一行的梯度相加：

```math
\frac{\partial L}{\partial E_{j,:}}=\sum_{b=1}^{B}\sum_{t=1}^{T}\mathbf{1}[I_{b,t}=j]\frac{\partial L}{\partial X_{b,t,:}}
```



```math
\frac{\partial L}{\partial E_{2,:}}=[1,0]+[2,3]=[3,3]
```

训练示例：目标向量 $`r=[1,0]`$，初始嵌入 $`e=[0.2,0.4]`$，学习率 $`\eta=0.1`$。平方损失及更新为：

```math
\begin{aligned}L(e)&=\tfrac{1}{2}\|e-r\|_2^2=\tfrac{1}{2}(0.64+0.16)=0.4,\\\nabla_e L&=e-r=[-0.8,0.4],\\e'&=e-\eta\nabla_eL=[0.28,0.36].\end{aligned}
```

这是示意损失，LLM 实际通常使用下一 token 的交叉熵。负采样中令 $`s=v^\top u`$ 为词与上下文的点积，$`\sigma(s)`$ 为 sigmoid：

```math
\sigma(s)=\frac{1}{1+e^{-s}},\qquad L=-\ln\sigma(s_+)-\sum_{i=1}^{k}\ln\sigma(-s_i^-)
```



```math
s_+=2,\ s_1^-=-1\implies L\approx0.126928+0.313262=0.440190
```

用 cosim 表示非零向量的余弦相似度（而不是角度的余弦函数）：

```math
\operatorname{cosim}(a,b)=\frac{a^\top b}{\|a\|_2\|b\|_2}=\frac{\sum_{j=1}^{d}a_jb_j}{\sqrt{\sum_{j=1}^{d}a_j^2}\sqrt{\sum_{j=1}^{d}b_j^2}}
```



```math
a=[1,0],\ b=[2,1],\ c=[-1,0]\quad\Longrightarrow\quad\operatorname{cosim}(a,b)=\frac{2}{\sqrt{5}}\approx0.8944,\quad \operatorname{cosim}(a,c)=-1
```

共享输出权重的 LM Head：

```math
\underbrace{z}_{1\times V}=\underbrace{h}_{1\times d}\underbrace{E^\top}_{d\times V}
```

注意共享的是参数，不是输出概率，也不会消除输出投影计算。参数量与内存：

```math
\begin{aligned}N_E&=Vd=50{,}000\times768=38{,}400{,}000,\\M_{\mathrm{FP16}}&=2N_E=76{,}800{,}000\ \text{bytes}=76.8\ \text{MB}.\end{aligned}
```



## 工程实践

查看 torch.nn.Embedding 和实验中的 TinyLM.head.weight。共享权重节省 $`Vd`$ 个权重及对应优化器状态，但仍需计算词表投影。100,000 乘 4096 的表以每元素两字节存储，约为 781 MiB。对 token 行向量取均值并不能保证检索质量。语义检索应采用为该目标训练并评估过的模型。

阅读共享实现中的 `embedding`，再运行定向测试。依赖安装见[实验课](13-Implementation-Experiments.CN.md)。

[共享实现](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_embedding_and_mlp
```

## 课程总结（Summary）

词元 ID 是地址，输入嵌入是可训练参数查表的结果；隐藏状态还包含后续网络计算得到的上下文信息。嵌入学习依赖训练目标和梯度，检索嵌入不能直接等同于输入嵌入。

## 面试题

1. 嵌入查表与矩阵乘法有何关系？输入、输出表共享时有什么变化？

[参考答案](Interview-Answers.CN.md#lesson-03)

## 一手参考资料

- [Neural probabilistic LM](https://jmlr.org/papers/v3/bengio03a.html)
- [Weight tying](https://arxiv.org/abs/1608.05859)
- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
