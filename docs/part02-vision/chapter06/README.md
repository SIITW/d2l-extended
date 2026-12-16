# 第 6 章　卷积神经网络

<a id="ch-6"></a><a id="ch-cnn"></a>

迄今构建的每个图像分类器，都忽略了图像的空间几何结构，将二维像素网格展平成一维向量. 第 [4](../../part01-foundations/chapter04/README.md#ch-4) 章的 MLP 把一张 $28\times28$ 的 Fashion-MNIST 照片当作由 $784$ 个数构成的无序列表：若对每张图像的像素应用相同的固定随机置换，再重新训练，MLP 会达到完全相同的准确率[^1]，尽管打乱的图像在人眼看来如同纯粹的静态噪声. 人通过轮廓和纹理识别运动鞋；这些是相邻像素组成的模式，而轮廓无论出现在画面何处，都具有相同意义.

神经科学提供了早期线索. 在对猫和猴子的经典实验中，Hubel 与 Wiesel 发现，早期视觉皮层神经元会对视野局部区域内具有方向性的边缘和条纹作出响应；每个神经元的这一局部区域称为感受野 ([Hubel and Wiesel 1959](../../references.md#bib-Hubel-Wiesel-1959); [Hubel and Wiesel 1962](../../references.md#bib-Hubel-Wiesel-1962); [Hubel and Wiesel 1968](../../references.md#bib-Hubel-Wiesel-1968)). 后来，[Field 1987](../../references.md#bib-Field-1987) 用一小组扫过图像各位置的局部滤波器，建模它们对自然图像的响应（图 [6.1](README.md#fig-6-1)）.

受这些发现启发，Fukushima 的 Neocognitron ([Fukushima 1980](../../references.md#bib-Fukushima-1980)) 将局部检测器组织为在空间上重复的层次结构；LeCun 及合作者展示了如何通过反向传播，端到端地训练这类架构来识别手写邮政编码 ([LeCun et al. 1989](../../references.md#bib-LeCun-Boser-Denker-ea-1989); [LeCun et al. 1995](../../references.md#bib-LeCun-Jackel-Bottou-ea-1995)). 训练后视觉网络的深层，甚至表现出与灵长类视觉通路较高阶段相似的表征 ([Kuzovkin et al. 2018](../../references.md#bib-Kuzovkin-Vicente-Petton-ea-2018))；不过，生物学提供的是架构灵感，而不是硅上计算的蓝图.

这些架构的核心是卷积层：将一个小型共享权重核，滑过图像的每个邻域. 每个输出单元只依赖附近像素，输入的平移只会使输出相应平移，将局部性和平移等变性直接纳入网络，同时使参数量降低若干数量级. 这些卷积神经网络（CNN）促成了 ImageNet 上具有转折意义的突破 ([Deng et al. 2009](../../references.md#bib-Deng-Dong-Socher-ea-2009); [Krizhevsky et al. 2012](../../references.md#bib-Krizhevsky-Sutskever-Hinton-2012))，并与视觉 Transformer（第 [11](../../part03-sequences-attention/chapter11/README.md#ch-11) 章）共同构成计算机视觉的基石.

本章分三步，从基本原理推导并构建 CNN. 首先说明，对稠密层施加局部性和平移等变性后，卷积是唯一的线性选择（第 [6.1](06-02.md#sec-6-1) 节）；随后实现二维互相关，通过梯度下降学习边缘检测核，把卷积改写为矩阵乘法（im2col），并追踪堆叠的层如何扩大感受野（第 [6.2](06-03.md#sec-6-2) 节）.

<a id="fig-6-1"></a>

![插图](../../../assets/figures/original-source-v1/fig-6-1-c296.webp)

**图 6.1**　六个感受野滤波器及其对自然图像的响应，改编自 [Field 1987](../../references.md#bib-Field-1987). 左图为滤波器，中图为输入图像，右图为滤波响应，按与各滤波器大小成比例的间隔取样. 不同滤波器响应不同的局部边缘模式.

接着，通过填充、步幅和膨胀（第 [6.3](06-04.md#sec-6-3) 节）、多通道滤波器组与 $1\times1$ 瓶颈（第 [6.4](06-05.md#sec-6-4) 节），以及局部与全局池化（第 [6.5](06-06.md#sec-6-5) 节），控制空间分辨率、视野和特征容量. 最后，将这些部件组装成 LeNet（第 [6.6](06-07.md#sec-6-6) 节），在 Fashion-MNIST 上与 MLP 比较，检查它学得的第一层滤波器，并在像素打乱的图像上重新训练 LeNet；由对称性，打乱不会改变 MLP 的准确率，从而可分离空间归纳偏置的作用. 现代深度卷积架构见第 [7](../chapter07/README.md#ch-7) 章.

[^1]: 编者注　 对一切图像使用相同的像素置换时，第一层权重的输入维也可以作相同置换，使模型输出逐样本不变. 由此可以说明两个问题的函数族等价. 要保证重训轨迹也一一对应，还须配对初值、批次与随机选择，并要求优化规则与置换可交换. 两次独立的随机训练即使精度分布相同，也未必给出完全相同的准确率.

## 本章目录

- [6.A　资源与延伸阅读](06-01.md)
- [6.1　从全连接层到卷积](06-02.md)
- [6.2　图像的卷积](06-03.md)
- [6.3　填充、步幅与膨胀](06-04.md)
- [6.4　多个输入与输出通道](06-05.md)
- [6.5　池化](06-06.md)
- [6.6　LeNet](06-07.md)
- [6.B　专题文献](06-08.md)

---

[上一章：第 5 章 计算](../../part01-foundations/chapter05/README.md) · [下一章：第 7 章 现代卷积神经网络](../chapter07/README.md) · [返回目录](../../contents.md) · [文档首页](../../index.md)
