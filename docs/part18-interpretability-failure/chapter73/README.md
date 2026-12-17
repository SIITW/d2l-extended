# 第 73 章　可解释性、特征归因与机制分析

<a id="ch-52"></a>

> 解释、干预与模型失效　 编者撰写　 [本章导图](README.md#unit-d52-image)　 [习题](73-08.md#qx-52)　 [文献](73-10.md#bx-refs-52)

相册里有两种鸟. 甲种的喙长而下弯，乙种的喙短而直. 照片恰好分两个周末拍摄，第一次在湖边拍到了所有的甲鸟，第二次在草地上拍到了所有的乙鸟. 从中挑一批照片测试，两个分类器都答对了每一道题. 现在收到一张新照片，草地上站着一只长弯喙的鸟. 两个分类器还会给出同样的答案吗？

先把一次预测拆开. 照片经过裁剪、缩放和标准化成为张量 $x$，网络将它变成中间表征 $h$，分类头给出两个未归一化分数（logit） $\ell_{\text{甲}}$ 和 $\ell_{\text{乙}}$. 本章先盯住一个数

<a id="eq-52-margin"></a>

$$
    \begin{aligned}
    s(x)=\ell_{\text{甲}}(x)-\ell_{\text{乙}}(x).
    \end{aligned} \tag{73.1}
$$

约定 $s>0$ 时选甲，否则选乙. 我们可以换掉照片里的水面，再算一次 $s$. 也可以沿用原照片，像[第 28.6 节](../../part09-language-models/chapter28/28-07.md#sec-18-6)那样，把某处激活替换成网络看另一张照片时得到的值，再走完余下的计算. 前一个实验问哪些输入影响了一次预测，后一个实验追问影响是怎样传到输出的. 为了能在纸上复核，我们自己构造相册、分数和网络，下面的数字都是教学算例.



---



<a id="unit-d52-image"></a>



## 52.0.A　从像素到判别分数的计算图



要比较不同的解释，先得有一个能核查中间结果的模型. 图 [73.S1](README.md#fig-d52-network) 给出这样一个卷积网络. 它的输入是一张只有十六个像素的灰度图. 沿图的上半部走，每块图像经过两个滤波器，正响应沿空间相加，得到两个数. 下半部的分类头既能分别读取这两个数，又能利用它们的乘积. 只要改变分类头的参数，就能在保持所有特征图不变的条件下改变判别规则. 反过来，我们也可以固定判别规则，改变生成这些特征图的计算. 这两种对照对检验解释很有用.

<a id="fig-d52-network"></a>

![TikZ 图](../../../assets/tikz/ch73/320cc11d50f9.svg)

**图 73.S1**　同一图像编码器上的三条读出路径. 蓝框与青框圈出两个有正响应的输入图块. 为便于沿图核算，空间汇聚取和，分类头另加一项乘积.



### 独立控制喙形与背景的图像构造



把图像沿两个方向各平分，得到四个 $2\times2$ 的图块. 每一块都用同一条规则画出来. 取全为 $1$ 的矩阵 $\mathbf 1$，另取两种明暗交替的图案

$$
    \begin{aligned}
    P=\begin{pmatrix}1&-1\\\\1&-1\end{pmatrix},\qquad
    Q=\begin{pmatrix}1&1\\\\-1&-1\end{pmatrix},\qquad
    X(u,v)=2\mathbf 1+uP+vQ .
    \end{aligned}
$$

增大 $u$，左列变亮，右列等量变暗. 增大 $v$，上行变亮，下行等量变暗. 两个方向都不改变均值. 用矩阵内积 $\langle U,V\rangle=\sum_{i,j}U_{ij}V_{ij}$ 检查，可得 $\langle P,Q\rangle=0$，二者同常数图的内积也为零，且各自的平方范数为 $4$. 因此一块图像只须做两次内积便能恢复两种对比度

<a id="eq-d52-filter"></a>

$$
    \langle P/4,X(u,v)\rangle=u,\qquad
    \langle Q/4,X(u,v)\rangle=v .
    \tag{73.S1}
$$

这给出了两个卷积核. 这里采用深度学习中常用的互相关记法，计算时不翻转核. 每次跨过两个像素，不填充边界，两个核便在同一组图块上分别给出四个数.

现在拿左上块的第一种对比度代表喙形，记为 $b$，用右下块的第二种对比度代表湖面，记为 $w$. 其余对比度一律取 $-1$. 生成的图像是一个分块矩阵

<a id="eq-d52-render"></a>

$$
    x(b,w)=
    \begin{pmatrix}X(b,-1)&X(-1,-1)\\
    X(-1,-1)&X(-1,w)\end{pmatrix},
    \qquad 0\le b,w\le1 .
    \tag{73.S2}
$$

设左上块为 $X(1,-1)$，其左上像素为 $2+1-1=2$，右上像素为 $2-1-1=0$，下排依次为 $4,2$. 同样算出右下块 $X(-1,1)$ 的两行为 $(2,4)$ 和 $(0,2)$. 两块具有相同的像素直方图，平均亮度也相同，滤波器却能把它们分开. 图 [73.S1](README.md#fig-d52-network) 中填的正是 $b=w=1$ 的像素值. 这里用纹理编码人工标记，便于把一次换鸟或换景落实为精确的像素运算. 自然图像中同一概念可由许多种纹理和形状共同表现，这个限制在迁移结论时很重要.



### 从共享参数到标量目标



设 $A^1,A^2$ 为两个通道经过整流线性单元后的特征图. 按式 [(73.S1)](README.md#eq-d52-filter)，激活前的第一张图只有左上格可取非负值，第二张图只有右下格可取非负值. 因而在式 [(73.S2)](README.md#eq-d52-render) 的整个输入族上，

$$
    \begin{aligned}
    A^1=\begin{pmatrix} b&0\\\\0&0\end{pmatrix},\qquad
    A^2=\begin{pmatrix}0&0\\\\0&w\end{pmatrix},\qquad
    h_k=\sum_{i,j}A^k_{ij},\qquad h=(b,w)^\top .
    \end{aligned}
$$

一批 $n$ 张图的形状从 $n\times1\times4\times4$ 变为 $n\times2\times2\times2$，汇聚后是 $n\times2$. 共享意味着同一核在四个位置反复使用. 计算这批图要做 $32n$ 次核系数与像素的乘法，却只需保存八个核系数. 本例把它们固定下来，不在训练中更新. 分类头含四个可调参数，

<a id="eq-d52-head"></a>

$$
    s=a+\theta_1 h_1+\theta_2 h_2+\theta_{12}h_1h_2,
    \qquad (\ell_{\text{甲}},\ell_{\text{乙}})=(s/2,-s/2).
    \tag{73.S3}
$$

两个分数相减恰好得到式 [(73.1)](README.md#eq-52-margin). 任取一对实数当作两个分数，同时给它们加上一个依赖输入的量 $c(x)$，两类的概率和分数差都不变，甲类未归一化分数的输入梯度却会多出 $\nabla c(x)$. 这也是固定解释目标的一个实质理由.

令 $y=1$ 表示甲种， $y=0$ 表示乙种. 对这两个分数施加 softmax，得到 $p_{\text{甲}}=\exp(s/2)/[\exp(s/2)+\exp(-s/2)]=\sigma(s)$. 把它代入单样本交叉熵并求导，

$$
    \begin{aligned}
    \mathcal L_y&=\log(1+\exp s)-ys,\\
    \frac{\partial\mathcal L_y}{\partial s}&=\sigma(s)-y,\\
    \nabla_{(a,\theta_1,\theta_2,\theta_{12})}\mathcal L_y
    &=(\sigma(s)-y)(1,h_1,h_2,h_1h_2)^\top .
    \end{aligned}
$$

图中这张照片属于甲种. 若初始四个参数均为零，则 $s=0$，损失为 $\log 2$，各分量的梯度均为 $-1/2$. 用步长 $1/2$ 做一次单样本梯度下降，四个参数变为 $1/4$. 再看这张照片，分数为 $1$，甲种概率变成 $\exp(1)/(1+\exp(1))$. 另给一张 $b=w=0$ 的照片，偏置也把它的分数从 $0$ 推到 $1/4$. 一次更新既改变了眼前的预测，也会影响共享参数的其他输入.

训练时求的是损失对可学习参数的梯度. 研究同一分类器对照片中某处的依赖时，保留这一步得到的参数，另求 $s$ 对输入或激活的梯度. 两次反向传播可以沿同一张图走，却从不同的标量出发，终止于不同的变量. 在只允许得到类别名称的查询接口上，两种梯度都不可直接取得. 此时还能验证换景前后是否改判，但无法从类别不变推知分数没有移动.



### 图像生成与分类头的实现



下面的 PyTorch 代码直接写出上述变换. 把最后一维为二的矩阵传给 `render`，每一行给出一对对比度. `stack` 的最后一维是同一块中的两个系数，`einsum` 将它同两张图案的编号相消. 此时下标依次代表样本、图块行、图块列、块内行、块内列. 拼回像素图要先交换图块列与块内行两个下标，否则四个图块的位置就会错乱.

```python
import torch
from torch import nn
from torch.nn import functional as F

def patterns(like):
    return like.new_tensor([[[1., -1.], [1., -1.]],
                            [[1., 1.], [-1., -1.]]])

def render(bw):
    b, w = bw.unbind(dim=1)
    off = -torch.ones_like(b)
    u = torch.stack([b, off, off, off], 1)
    v = torch.stack([off, off, off, w], 1)
    uv = torch.stack([u, v], -1).reshape(-1, 2, 2, 2)
    tiles = 2 + torch.einsum("nijk,krs->nijrs",
                             uv, patterns(bw))
    return tiles.permute(0, 1, 3, 2, 4).reshape(-1, 1, 4, 4)

class Album(nn.Module):
    def __init__(self):
        super().__init__()
        self.coef = nn.Parameter(torch.zeros(4))
        kernel = patterns(self.coef)[:, None] / 4
        self.register_buffer("kernel", kernel)

    def maps(self, x):
        return F.conv2d(x, self.kernel, stride=2).relu()

    def read(self, h):
        a, t, u, v = self.coef.unbind()
        b, w = h.unbind(dim=1)
        return a + t*b + u*w + v*b*w

    def forward(self, x):
        return self.read(self.maps(x).sum((2, 3)))
```

`kernel` 随模型一起保存和移动，但不会出现在交给优化器的参数表中. `forward` 为每张图保留一个分数差，训练时可直接使用以分数为输入的二元交叉熵. 这与先构造两个分数再求多类交叉熵在数学上等价，标签 $1$ 在这里表示甲，若改写成多类接口要按分数的排列次序重新核对标签下标.

```python
net = Album()
bw = torch.tensor([[1., 1.], [1., 0.], [0., 1.], [0., 0.]])
images = render(bw)
assert torch.allclose(net.maps(images).sum((2, 3)), bw)
opt = torch.optim.SGD(net.parameters(), lr=0.5)
opt.zero_grad()
loss = F.binary_cross_entropy_with_logits(
    net(images[:1]), bw[:1, 0])
loss.backward()
opt.step()
with torch.no_grad():
    assert torch.allclose(net.coef, torch.full((4,), 0.25))
    scores = net(images)
    ref = scores.new_tensor([1., 0.5, 0.5, 0.25])
    torch.testing.assert_close(scores, ref)
```

按这四行的次序，纸上预期得到的 `scores` 为 $(1,1/2,1/2,1/4)$. 中间两行的分数相同，喙形却不同. 为弄清这一现象，下面先把图像编码器固定，只把它给出的两项标记交给不同的分类器，再逐层回到像素空间.

## 本章目录

- [73.1　局部解释、全局规律与透明模型](73-01.md)
- [73.2　局部代理、SHAP 与参照分布](73-02.md)
- [73.3　梯度、积分梯度与参考输入](73-03.md)
- [73.4　卷积特征与类激活图](73-04.md)
- [73.5　探测、稀疏特征与机制定位](73-05.md)
- [73.6　从语言模型干预到跨模态解释](73-06.md)
- [73.7　忠实性、分布变化与条件补全](73-07.md)
- [73.A　习题](73-08.md)
- [73.B　习题解答](73-09.md)
- [73.C　本章参考文献](73-10.md)
- [73.D　专题文献](73-11.md)

---

[上一章：第 72 章 多模态融合、生成与交互](../../part17-multimodal/chapter72/README.md) · [下一章：第 83 章 AlphaFold 与蛋白质结构预测](../../part20-science/chapter83/README.md) · [返回目录](../../contents.md) · [文档首页](../../index.md)
