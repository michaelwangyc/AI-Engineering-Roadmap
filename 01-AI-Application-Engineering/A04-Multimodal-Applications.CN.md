# A04 · 多模态应用 · Multimodal Applications

[English](A04-Multimodal-Applications.md) · [简体中文](A04-Multimodal-Applications.CN.md) · ← [A03-Context-Engineering](A03-Context-Engineering.CN.md) · [目录 / Index](README.CN.md) · [A05-Tool-Calling](A05-Tool-Calling.CN.md) →

## 概览与动机

状态面板有指示灯却没有可搜索文字。多模态应用（Multimodal Application）需要可复现的像素到证据映射。

**先修** · [01-Linear-Algebra.CN](../00-Foundations/02-ML-DL-Fundamentals/01-Linear-Algebra.CN.md)

**学习目标与提纲** · 先跟踪下述决策并手推规则，再复现 `test_pixels` 并论证一种设计改动。

## 工作机制

将固定裁剪区解码为二乘二灰度图。先验证按行排列的四个无符号样本，再计算标签。只将标签追加到查询。生产引用应保留原图坐标。标签是观测，不授予权限。

## 推导

均值池化（mean pooling）将四个亮度投影到常量向量上。除以四保持 0 到 255 的尺度。阈值比较两边乘四避免舍入。用宽整数累加防止 uint8 溢出。

```math
a=\mathbf{1}\left[\frac{1}{4}\sum_{i=1}^{4}p_i\ge128\right]=\mathbf{1}\left[\sum_i p_i\ge512\right]
```

## 综合例题

四个 127 合计 508，normal 标签无命中。每个加一得到 512，生成 alert，找到 d2。跳变源于策略选择。依赖此触发器前应扫描不同照明。

## 动手实现

[AgentForge](../06-Projects/AgentForge/README.CN.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

从仓库根目录进入实验目录，先预测输出再运行探针。

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_pixels
python3 -B - <<'PY'
from forge import *
a = Forge()
print(Forge().run("",pixels=[128]*4))
a.db.close()
PY
```

Python 3.12 实测

```text
{'status': 'ok', 'trace': ['search', 'answer'], 'citation': 'd2', 'answer': 'disk alert rotate logs'}
```

## 回归测试精读

将一个 128 换成 127。均值仅降 0.25，查询却完全改变。双阈值设计可让边界图像进入人工复核，报告分类错误时同步报告复核量。

```python
def test_pixels(self):
    self.assertEqual(image_label([128]*4), "alert")
    self.assertEqual(image_label([127]*4), "normal")
    with self.assertRaises(ValueError):
        image_label([True]*4)
    self.assertEqual(self.a.run("", pixels=[200]*4)["citation"], "d2")
```

## 工程取舍与总结

池化丢失位置。OCR 可读标签，图块嵌入（patch embeddings）以更高成本保留局部特征。对成对裁剪做模糊和旋转实验。写入前让不确定图像进入复核。

## 独立练习

比较 [255,255,0,0] 及逆序。

## Interview · Multimodal Applications

1. What does pooling discard?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_pixels`?
4. When is OCR preferable?
5. Why can bright pixels yield normal?
6. How would you preserve provenance?
7. Compare [255,255,0,0] with its reversal.

[Answers / 参考答案](Answers.CN.md#a04) · [Primary reading / 原始资料](https://arxiv.org/abs/2010.11929)

[English](A04-Multimodal-Applications.md) · [简体中文](A04-Multimodal-Applications.CN.md) · ← [A03-Context-Engineering](A03-Context-Engineering.CN.md) · [目录 / Index](README.CN.md) · [A05-Tool-Calling](A05-Tool-Calling.CN.md) →
