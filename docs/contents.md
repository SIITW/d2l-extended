# 完整目录

全书共 **21 篇 · 87 章 · 807 节**（正文 682 节 + 15 个数学专题 125 节）。可先从下表快速定位到任意一篇，或使用右上角搜索直接检索概念与公式。

| 篇 | 章节范围 | 快速跳转 |
|---|---|---|
| **第 1 篇　从数据到神经网络** | 第 1–5 章（5 章） | [直达本篇](#part-01) |
| **第 2 篇　从像素到物体** | 第 6–8 章（3 章） | [直达本篇](#part-02) |
| **第 3 篇　序列、注意力与状态** | 第 9–12 章（4 章） | [直达本篇](#part-03) |
| **第 4 篇　训练算法与计算性能** | 第 13–16 章（4 章） | [直达本篇](#part-04) |
| **第 5 篇　从线性代数到优化理论** | 第 17–19 章（3 章） | [直达本篇](#part-05) |
| **第 6 篇　概率、信息与统计学习** | 第 20–22 章（3 章） | [直达本篇](#part-06) |
| **第 7 篇　结构化推断与不确定性** | 第 23–25 章（3 章） | [直达本篇](#part-07) |
| **第 8 篇　强化学习与控制** | 第 26–27 章（2 章） | [直达本篇](#part-08) |
| **第 9 篇　从使用语言模型到预训练** | 第 28–31 章（4 章） | [直达本篇](#part-09) |
| **第 10 篇　训练硬件与分布式并行** | 第 32–33 章（2 章） | [直达本篇](#part-10) |
| **第 11 篇　从示范、偏好与验证中学习** | 第 34–36 章（3 章） | [直达本篇](#part-11) |
| **第 12 篇　压缩、推理与架构权衡** | 第 37–40 章（4 章） | [直达本篇](#part-12) |
| **第 13 篇　智能体与可验证推理** | 第 41–46 章（6 章） | [直达本篇](#part-13) |
| **第 14 篇　表示学习、迁移与语言应用** | 第 47–53 章（7 章） | [直达本篇](#part-14) |
| **第 15 篇　图、推荐与结构化数据** | 第 54–59 章（6 章） | [直达本篇](#part-15) |
| **第 16 篇　连续动力学与生成机制** | 第 60–66 章（7 章） | [直达本篇](#part-16) |
| **第 17 篇　视觉、语音与多模态学习** | 第 67–72 章（6 章） | [直达本篇](#part-17) |
| **第 18 篇　解释、干预与模型失效** | 第 73–75 章（3 章） | [直达本篇](#part-18) |
| **第 19 篇　世界模型、博弈与具身智能** | 第 76–80 章（5 章） | [直达本篇](#part-19) |
| **第 20 篇　科学计算与结构预测** | 第 81–85 章（5 章） | [直达本篇](#part-20) |
| **第 21 篇　隐私、公平与上线维护** | 第 86–87 章（2 章） | [直达本篇](#part-21) |

---

<a id="part-01"></a>

## 第 1 篇　从数据到神经网络
> 一台秤坏了，只能给出原始电压. 给它几组砝码的读数，能否刻出一条新的刻度？把砝码换成一张服装照片，答案变成十个类别，哪些计算能原封不动地沿用？这一篇从两张小表出发，走完从样本到预测、从误差到参数更新的第一圈.

### 第 1 章　预备知识

- [1.1　数据操作](part01-foundations/chapter01/01-01.md)
- [1.2　数据预处理](part01-foundations/chapter01/01-02.md)
- [1.3　线性代数](part01-foundations/chapter01/01-03.md)
- [1.4　微积分](part01-foundations/chapter01/01-04.md)
- [1.5　自动微分](part01-foundations/chapter01/01-05.md)
- [1.6　概率与统计](part01-foundations/chapter01/01-06.md)
- [1.A　专题文献](part01-foundations/chapter01/01-07.md)

### 第 2 章　线性回归

- [2.1　线性回归](part01-foundations/chapter02/02-01.md)
- [2.2　合成数据](part01-foundations/chapter02/02-02.md)
- [2.3　从零实现线性回归](part01-foundations/chapter02/02-03.md)
- [2.4　面向对象的实现设计](part01-foundations/chapter02/02-04.md)
- [2.5　线性回归的简洁实现](part01-foundations/chapter02/02-05.md)
- [2.6　泛化](part01-foundations/chapter02/02-06.md)
- [2.7　权重衰减](part01-foundations/chapter02/02-07.md)
- [2.A　专题文献](part01-foundations/chapter02/02-08.md)

### 第 3 章　线性分类

- [3.1　Softmax 回归](part01-foundations/chapter03/03-01.md)
- [3.2　图像分类数据](part01-foundations/chapter03/03-02.md)
- [3.3　Softmax 回归的实现](part01-foundations/chapter03/03-03.md)
- [3.4　衡量分类器](part01-foundations/chapter03/03-04.md)
- [3A　分类损失与概率校准](part01-foundations/chapter03/03-05.md)
- [3A.1　对数几率与 Softmax 概率](part01-foundations/chapter03/03-06.md)
- [3A.2　对数配分函数与先验偏置](part01-foundations/chapter03/03-07.md)
- [3A.3　局部展开、曲率与梯度](part01-foundations/chapter03/03-08.md)
- [3A.4　概率预测的评分规则](part01-foundations/chapter03/03-09.md)
- [3A.5　温度缩放与标签平滑](part01-foundations/chapter03/03-10.md)
- [3A.6　校准曲线及分组误差](part01-foundations/chapter03/03-11.md)
- [3A.7　稀疏概率映射与广义熵](part01-foundations/chapter03/03-12.md)
- [3A.8　多标签分类与集合损失](part01-foundations/chapter03/03-13.md)
- [3A.9　对数域计算与分块归约](part01-foundations/chapter03/03-14.md)
- [拓展阅读文献](part01-foundations/chapter03/03-15.md)
- [3.5　分类中的泛化](part01-foundations/chapter03/03-16.md)
- [3.6　环境与分布偏移](part01-foundations/chapter03/03-17.md)
- [3.A　专题文献](part01-foundations/chapter03/03-18.md)

### 第 4 章　多层感知机

- [4.1　多层感知机](part01-foundations/chapter04/04-01.md)
- [4.2　实现](part01-foundations/chapter04/04-02.md)
- [4.3　反向传播](part01-foundations/chapter04/04-03.md)
- [4.4　数值稳定性与初始化](part01-foundations/chapter04/04-04.md)
- [4A　深层网络的信号传播与参数化](part01-foundations/chapter04/04-05.md)
- [4A.1　初始化与前向二阶矩](part01-foundations/chapter04/04-06.md)
- [4A.2　激活存活率与信号相关性](part01-foundations/chapter04/04-07.md)
- [4A.3　残差路径上的信号和梯度](part01-foundations/chapter04/04-08.md)
- [4A.4　归一化层的几何与雅可比矩阵](part01-foundations/chapter04/04-09.md)
- [4A.5　归一化的位置及残差动力学](part01-foundations/chapter04/04-10.md)
- [4A.6　尺度不变性与有效学习率](part01-foundations/chapter04/04-11.md)
- [4A.7　宽度缩放与特征学习](part01-foundations/chapter04/04-12.md)
- [4A.8　深度缩放与更新幅度](part01-foundations/chapter04/04-13.md)
- [4A.9　跨层信息的保留与实验判据](part01-foundations/chapter04/04-14.md)
- [拓展阅读文献](part01-foundations/chapter04/04-15.md)
- [4.5　深度学习中的泛化](part01-foundations/chapter04/04-16.md)
- [4.6　暂退法](part01-foundations/chapter04/04-17.md)
- [4.7　在 Kaggle 上预测房价](part01-foundations/chapter04/04-18.md)
- [4.A　专题文献](part01-foundations/chapter04/04-19.md)

### 第 5 章　计算

- [5.A　资源与延伸阅读](part01-foundations/chapter05/05-01.md)
- [5.1　模块与模型构建](part01-foundations/chapter05/05-02.md)
- [5.2　参数、状态与内存](part01-foundations/chapter05/05-03.md)
- [5.3　初始化](part01-foundations/chapter05/05-04.md)
- [5.4　自定义层与函数](part01-foundations/chapter05/05-05.md)
- [5.5　数值格式](part01-foundations/chapter05/05-06.md)
- [5.6　保存、载入与预训练权重](part01-foundations/chapter05/05-07.md)
- [5.7　GPU、设备与内存](part01-foundations/chapter05/05-08.md)
- [5.8　可复现性与检查](part01-foundations/chapter05/05-09.md)
- [5.B　专题文献](part01-foundations/chapter05/05-10.md)

<a id="part-02"></a>

## 第 2 篇　从像素到物体
> 两张照片里是同一只猫，一张居中，一张只露出角落里的耳朵. 分类器要对这点位移不敏感，检测器却必须说出耳朵移到了哪里. 先看网络怎样利用局部邻域，再沿着特征图往回找，看看空间位置在哪一步丢失、又怎样找回来.

### 第 6 章　卷积神经网络

- [6.A　资源与延伸阅读](part02-vision/chapter06/06-01.md)
- [6.1　从全连接层到卷积](part02-vision/chapter06/06-02.md)
- [6.2　图像的卷积](part02-vision/chapter06/06-03.md)
- [6.3　填充、步幅与膨胀](part02-vision/chapter06/06-04.md)
- [6.4　多个输入与输出通道](part02-vision/chapter06/06-05.md)
- [6.5　池化](part02-vision/chapter06/06-06.md)
- [6.6　LeNet](part02-vision/chapter06/06-07.md)
- [6.B　专题文献](part02-vision/chapter06/06-08.md)

### 第 7 章　现代卷积神经网络

- [7.1　AlexNet 与学得的图像表示](part02-vision/chapter07/07-01.md)
- [7.2　块、瓶颈与分支：VGG、NiN、GoogLeNet](part02-vision/chapter07/07-02.md)
- [7.3　归一化层](part02-vision/chapter07/07-03.md)
- [7.4　残差网络](part02-vision/chapter07/07-04.md)
- [7.5　高效卷积网络](part02-vision/chapter07/07-05.md)
- [7.6　卷积网络的现代训练配方](part02-vision/chapter07/07-06.md)
- [7.7　ConvNeXt：逐步改造 ResNet](part02-vision/chapter07/07-07.md)
- [7.8　卷积网络设计空间](part02-vision/chapter07/07-08.md)
- [7.A　专题文献](part02-vision/chapter07/07-09.md)

### 第 8 章　计算机视觉

- [8.1　图像增广](part02-vision/chapter08/08-01.md)
- [8.2　微调](part02-vision/chapter08/08-02.md)
- [8.3　目标检测与边界框](part02-vision/chapter08/08-03.md)
- [8.4　锚框](part02-vision/chapter08/08-04.md)
- [8.5　多尺度目标检测](part02-vision/chapter08/08-05.md)
- [8.6　目标检测数据集](part02-vision/chapter08/08-06.md)
- [8.7　单次多框检测](part02-vision/chapter08/08-07.md)
- [8.8　基于区域的卷积神经网络（R-CNN）](part02-vision/chapter08/08-08.md)
- [8.9　语义分割与数据集](part02-vision/chapter08/08-09.md)
- [8.10　转置卷积](part02-vision/chapter08/08-10.md)
- [8.11　全卷积网络](part02-vision/chapter08/08-11.md)
- [8.12　神经风格迁移](part02-vision/chapter08/08-12.md)
- [8.13　Kaggle图像分类竞赛（CIFAR-10）](part02-vision/chapter08/08-13.md)
- [8.14　Kaggle狗品种识别竞赛（ImageNet Dogs）](part02-vision/chapter08/08-14.md)
- [8.A　专题文献](part02-vision/chapter08/08-15.md)

<a id="part-03"></a>

## 第 3 篇　序列、注意力与状态
> 读到句末的一个代词，怎样知道它指的是谁？可以把前文压缩到当前状态里，也可以在需要时回头找. 比较两者时要同时看信息保留了多久、读一次要付多少代价，以及哪几步非得串行完成.

### 第 9 章　序列模型

- [9.1　处理序列](part03-sequences-attention/chapter09/09-01.md)
- [9.2　从文本到词元](part03-sequences-attention/chapter09/09-02.md)
- [9.3　语言模型](part03-sequences-attention/chapter09/09-03.md)
- [9A　分词、序列概率与上下文建模](part03-sequences-attention/chapter09/09-04.md)
- [9A.1　字节编码与可逆性](part03-sequences-attention/chapter09/09-05.md)
- [9A.2　合并规则与词表构造](part03-sequences-attention/chapter09/09-06.md)
- [9A.3　切分格上的最优路径与边缘概率](part03-sequences-attention/chapter09/09-07.md)
- [9A.4　隐式切分与词频估计](part03-sequences-attention/chapter09/09-08.md)
- [9A.5　随机切分与训练目标](part03-sequences-attention/chapter09/09-09.md)
- [9A.6　不完整词元的前缀概率](part03-sequences-attention/chapter09/09-10.md)
- [9A.7　折扣估计与回退平滑](part03-sequences-attention/chapter09/09-11.md)
- [9A.8　可变阶上下文模型](part03-sequences-attention/chapter09/09-12.md)
- [9A.9　按字节归一化的编码长度](part03-sequences-attention/chapter09/09-13.md)
- [拓展阅读文献](part03-sequences-attention/chapter09/09-14.md)
- [9.4　循环神经网络](part03-sequences-attention/chapter09/09-15.md)
- [9.5　通过时间反向传播](part03-sequences-attention/chapter09/09-16.md)
- [9.6　解码与生成](part03-sequences-attention/chapter09/09-17.md)
- [9.A　专题文献](part03-sequences-attention/chapter09/09-18.md)

### 第 10 章　注意力

- [10.1　查询、键和值](part03-sequences-attention/chapter10/10-01.md)
- [10.2　注意力评分与掩码](part03-sequences-attention/chapter10/10-02.md)
- [10.3　自注意力与多个头](part03-sequences-attention/chapter10/10-03.md)
- [10.4　位置信息](part03-sequences-attention/chapter10/10-04.md)
- [10A　相对位置、旋转编码与长度外推](part03-sequences-attention/chapter10/10-05.md)
- [10A.1　排列等变性与因果顺序](part03-sequences-attention/chapter10/10-06.md)
- [10A.2　相对位置与旋转内积](part03-sequences-attention/chapter10/10-07.md)
- [10A.3　平移群的实正交表示](part03-sequences-attention/chapter10/10-08.md)
- [10A.4　频谱分辨率与相位混叠](part03-sequences-attention/chapter10/10-09.md)
- [10A.5　注意力的归一化与距离偏置](part03-sequences-attention/chapter10/10-10.md)
- [10A.6　位置插值与分频段外推](part03-sequences-attention/chapter10/10-11.md)
- [10A.7　增量解码中的坐标一致性](part03-sequences-attention/chapter10/10-12.md)
- [10A.8　多维位置与跨模态坐标](part03-sequences-attention/chapter10/10-13.md)
- [10A.9　有效上下文长度的测量](part03-sequences-attention/chapter10/10-14.md)
- [拓展阅读文献](part03-sequences-attention/chapter10/10-15.md)
- [10.5　注意力的成本](part03-sequences-attention/chapter10/10-16.md)
- [10.6　窗口注意力与线性注意力](part03-sequences-attention/chapter10/10-17.md)
- [10.7　注意力回路](part03-sequences-attention/chapter10/10-18.md)
- [10.8　延伸阅读](part03-sequences-attention/chapter10/10-19.md)
- [10.A　专题文献](part03-sequences-attention/chapter10/10-20.md)

### 第 11 章　Transformer

- [11.1　Transformer 块](part03-sequences-attention/chapter11/11-01.md)
- [11.2　仅解码器语言模型（GPT）](part03-sequences-attention/chapter11/11-02.md)
- [11.3　KV 缓存与缓存缩减](part03-sequences-attention/chapter11/11-03.md)
- [11.4　编码器、解码器与交叉注意力](part03-sequences-attention/chapter11/11-04.md)
- [11.5　视觉 Transformer（ViT）](part03-sequences-attention/chapter11/11-05.md)
- [11.6　缩放定律](part03-sequences-attention/chapter11/11-06.md)
- [11A　缩放定律的估计与检验](part03-sequences-attention/chapter11/11-07.md)
- [11A.1　比较损失时的计量单位](part03-sequences-attention/chapter11/11-08.md)
- [11A.2　计算预算与最优分配](part03-sequences-attention/chapter11/11-09.md)
- [11A.3　参数可辨识性与试验设计](part03-sequences-attention/chapter11/11-10.md)
- [11A.4　非线性拟合与外推不确定性](part03-sequences-attention/chapter11/11-11.md)
- [11A.5　重复训练与有效数据量](part03-sequences-attention/chapter11/11-12.md)
- [11A.6　词表容量与低频覆盖](part03-sequences-attention/chapter11/11-13.md)
- [11A.7　连续损失与离散能力指标](part03-sequences-attention/chapter11/11-14.md)
- [11A.8　加入推理开销的预算模型](part03-sequences-attention/chapter11/11-15.md)
- [11A.9　留出检验与外推误差](part03-sequences-attention/chapter11/11-16.md)
- [拓展阅读文献](part03-sequences-attention/chapter11/11-17.md)
- [11.7　混合专家（MoE）](part03-sequences-attention/chapter11/11-18.md)
- [11B　稀疏专家网络的路由与负载均衡](part03-sequences-attention/chapter11/11-19.md)
- [11B.1　专家层的张量布局与细粒度分工](part03-sequences-attention/chapter11/11-20.md)
- [11B.2　离散选择下的门控梯度](part03-sequences-attention/chapter11/11-21.md)
- [11B.3　专家容量与溢出概率](part03-sequences-attention/chapter11/11-22.md)
- [11B.4　容量约束下的全局指派](part03-sequences-attention/chapter11/11-23.md)
- [11B.5　均衡辅助损失的含义与局限](part03-sequences-attention/chapter11/11-24.md)
- [11B.6　基于偏置反馈的负载调节](part03-sequences-attention/chapter11/11-25.md)
- [11B.7　按专家选择与动态计算量](part03-sequences-attention/chapter11/11-26.md)
- [11B.8　专家并行的通信代价](part03-sequences-attention/chapter11/11-27.md)
- [11B.9　解码负载分布与路由评估](part03-sequences-attention/chapter11/11-28.md)
- [拓展阅读文献](part03-sequences-attention/chapter11/11-29.md)
- [11.8　延伸阅读](part03-sequences-attention/chapter11/11-30.md)
- [11.A　专题文献](part03-sequences-attention/chapter11/11-31.md)

### 第 12 章　状态空间模型

- [12.1　门控循环网络](part03-sequences-attention/chapter12/12-01.md)
- [12.2　序列到序列学习](part03-sequences-attention/chapter12/12-02.md)
- [12.3　线性递推与并行扫描](part03-sequences-attention/chapter12/12-03.md)
- [12.4　状态空间模型](part03-sequences-attention/chapter12/12-04.md)
- [12.5　选择性状态空间模型](part03-sequences-attention/chapter12/12-05.md)
- [12.6　矩阵状态递推](part03-sequences-attention/chapter12/12-06.md)
- [12.7　delta 规则](part03-sequences-attention/chapter12/12-07.md)
- [12A　线性注意力与矩阵状态记忆](part03-sequences-attention/chapter12/12-08.md)
- [12A.1　精确注意力的分块归约](part03-sequences-attention/chapter12/12-09.md)
- [12A.2　核映射与递推充分统计量](part03-sequences-attention/chapter12/12-10.md)
- [12A.3　状态容量与可恢复性](part03-sequences-attention/chapter12/12-11.md)
- [12A.4　遗忘因子与有效记忆长度](part03-sequences-attention/chapter12/12-12.md)
- [12A.5　增量纠错与门控写入](part03-sequences-attention/chapter12/12-13.md)
- [12A.6　测试时学习与在线更新](part03-sequences-attention/chapter12/12-14.md)
- [12A.7　分块递推及三角方程组](part03-sequences-attention/chapter12/12-15.md)
- [12A.8　逐通道衰减与缓存开销](part03-sequences-attention/chapter12/12-16.md)
- [12A.9　独立擦除门与写入门](part03-sequences-attention/chapter12/12-17.md)
- [拓展阅读文献](part03-sequences-attention/chapter12/12-18.md)
- [12.8　混合架构](part03-sequences-attention/chapter12/12-19.md)
- [12.9　延伸阅读](part03-sequences-attention/chapter12/12-20.md)
- [12.A　专题文献](part03-sequences-attention/chapter12/12-21.md)

<a id="part-04"></a>

## 第 4 篇　训练算法与计算性能
> 把同一网络交给两台机器. 一台跑得快，却要更新更多次才达到相同误差. 另一台能放下更大的批量，却常常在等数据. 先把一次更新对目标函数的影响和一次更新的实际代价分开，再讨论怎样在预算里选训练方案.

### 第 13 章　优化算法

- [13.1　损失景观与梯度下降](part04-training-performance/chapter13/13-01.md)
- [13.2　随机梯度下降与小批量梯度下降](part04-training-performance/chapter13/13-02.md)
- [13.3　两个测试模型](part04-training-performance/chapter13/13-03.md)
- [13.4　动量](part04-training-performance/chapter13/13-04.md)
- [13.5　Adam 与 AdamW](part04-training-performance/chapter13/13-05.md)
- [13.6　Muon](part04-training-performance/chapter13/13-06.md)
- [13.7　学习率日程](part04-training-performance/chapter13/13-07.md)
- [13.8　批量大小](part04-training-performance/chapter13/13-08.md)
- [13.9　扩大规模](part04-training-performance/chapter13/13-09.md)
- [13.10　实践](part04-training-performance/chapter13/13-10.md)
- [13A　随机梯度的噪声与步长选择](part04-training-performance/chapter13/13-11.md)
- [13A.1　抽样机制与条件无偏性](part04-training-performance/chapter13/13-12.md)
- [13A.2　稳定区间与平稳方差](part04-training-performance/chapter13/13-13.md)
- [13A.3　末次迭代与迭代平均](part04-training-performance/chapter13/13-14.md)
- [13A.4　批量大小与步长缩放](part04-training-performance/chapter13/13-15.md)
- [13A.5　动量与梯度的时间相关性](part04-training-performance/chapter13/13-16.md)
- [13A.6　二阶矩估计与逐坐标步长](part04-training-performance/chapter13/13-17.md)
- [13A.7　权重衰减与尺度变化](part04-training-performance/chapter13/13-18.md)
- [13A.8　学习率日程和训练时域](part04-training-performance/chapter13/13-19.md)
- [13A.9　参数平均与模型选择](part04-training-performance/chapter13/13-20.md)
- [拓展阅读文献](part04-training-performance/chapter13/13-21.md)
- [13.11　延伸阅读](part04-training-performance/chapter13/13-22.md)
- [13.A　专题文献](part04-training-performance/chapter13/13-23.md)

### 第 14 章　计算性能

- [14.1　性能模型](part04-training-performance/chapter14/14-01.md)
- [14.2　硬件](part04-training-performance/chapter14/14-02.md)
- [14.3　计算图与编译](part04-training-performance/chapter14/14-03.md)
- [14.4　内存与精度](part04-training-performance/chapter14/14-04.md)
- [14.5　多 GPU 的基本原理](part04-training-performance/chapter14/14-05.md)
- [14.6　数据并行实践](part04-training-performance/chapter14/14-06.md)
- [14.7　训练状态分片](part04-training-performance/chapter14/14-07.md)
- [14.8　案例研究：优化 Transformer](part04-training-performance/chapter14/14-08.md)
- [14.9　延伸阅读](part04-training-performance/chapter14/14-09.md)

### 第 15 章　深度学习工具

- [15.A　资源与延伸阅读](part04-training-performance/chapter15/15-01.md)
- [15.1　笔记本](part04-training-performance/chapter15/15-02.md)
- [15.2　Colab和Kaggle](part04-training-performance/chapter15/15-03.md)
- [15.3　云计算](part04-training-performance/chapter15/15-04.md)
- [15.4　硬件](part04-training-performance/chapter15/15-05.md)
- [15.5　生态系统](part04-training-performance/chapter15/15-06.md)
- [15.6　分布式模型训练](part04-training-performance/chapter15/15-07.md)
- [15.7　模型服务](part04-training-performance/chapter15/15-08.md)
- [15.8　贡献者指南](part04-training-performance/chapter15/15-09.md)

### 第 16 章　超参数优化

- [16.1　什么是超参数优化？](part04-training-performance/chapter16/16-01.md)
- [16.2　超参数优化 API](part04-training-performance/chapter16/16-02.md)
- [16.3　异步随机搜索](part04-training-performance/chapter16/16-03.md)
- [16.4　多保真度超参数优化](part04-training-performance/chapter16/16-04.md)
- [16.5　异步逐次减半](part04-training-performance/chapter16/16-05.md)
- [16.A　专题文献](part04-training-performance/chapter16/16-06.md)

<a id="part-05"></a>

## 第 5 篇　从线性代数到优化理论
> 把一个瘦长的碗放在桌上，在碗壁上画一条最陡的下坡线. 如果沿线走固定长度，落点可能比起点还高. 这件事需要三种语言来说明. 线性代数找出碗的主轴，微分量出局部曲率，优化理论给出一步的安全尺度.

### 第 17 章　线性代数

- [17.1　向量、角度与投影](part05-optimization-math/chapter17/17-01.md)
- [17.2　矩阵作为线性映射](part05-optimization-math/chapter17/17-02.md)
- [17.3　特征分解](part05-optimization-math/chapter17/17-03.md)
- [17.4　实际中的谱分析](part05-optimization-math/chapter17/17-04.md)
- [17.5　奇异值分解与低秩近似](part05-optimization-math/chapter17/17-05.md)
- [17.6　进一步阅读](part05-optimization-math/chapter17/17-06.md)

### 第 18 章　微积分与自动微分

- [18.1　单变量微积分](part05-optimization-math/chapter18/18-01.md)
- [18.2　多变量微积分](part05-optimization-math/chapter18/18-02.md)
- [18.3　计算图上的链式法则](part05-optimization-math/chapter18/18-03.md)
- [18.4　矩阵微积分](part05-optimization-math/chapter18/18-04.md)
- [18.5　自动微分](part05-optimization-math/chapter18/18-05.md)
- [18.6　积分学](part05-optimization-math/chapter18/18-06.md)
- [18.7　期望及其梯度](part05-optimization-math/chapter18/18-07.md)
- [18.8　延伸阅读](part05-optimization-math/chapter18/18-08.md)

### 第 19 章　优化

- [19.A　记号](part05-optimization-math/chapter19/19-01.md)
- [19.1　梯度下降与曲率](part05-optimization-math/chapter19/19-02.md)
- [19.2　曲率方法：Newton、拟Newton与信赖域](part05-optimization-math/chapter19/19-03.md)
- [19.3　凸性](part05-optimization-math/chapter19/19-04.md)
- [19.4　随机梯度方法](part05-optimization-math/chapter19/19-05.md)
- [19.5　自适应方法](part05-optimization-math/chapter19/19-06.md)
- [19.6　约束优化](part05-optimization-math/chapter19/19-07.md)
- [19A　矩阵优化与谱几何](part05-optimization-math/chapter19/19-08.md)
- [19A.1　范数约束下的最速下降](part05-optimization-math/chapter19/19-09.md)
- [19A.2　矩阵极分解与奇异方向](part05-optimization-math/chapter19/19-10.md)
- [19A.3　双侧预条件与矩阵函数](part05-optimization-math/chapter19/19-11.md)
- [19A.4　Muon 的更新次序与动量](part05-optimization-math/chapter19/19-12.md)
- [19A.5　谱范数估计与 Newton--Schulz 迭代](part05-optimization-math/chapter19/19-13.md)
- [19A.6　有限步近似和舍入误差](part05-optimization-math/chapter19/19-14.md)
- [19A.7　层宽与更新尺度](part05-optimization-math/chapter19/19-15.md)
- [19A.8　正交约束与切空间](part05-optimization-math/chapter19/19-16.md)
- [19A.9　局部几何与收敛条件](part05-optimization-math/chapter19/19-17.md)
- [拓展阅读文献](part05-optimization-math/chapter19/19-18.md)
- [19.7　对偶性](part05-optimization-math/chapter19/19-19.md)
- [19.8　数值稳定性与条件性](part05-optimization-math/chapter19/19-20.md)
- [19.9　延伸阅读](part05-optimization-math/chapter19/19-21.md)
- [19.B　专题文献](part05-optimization-math/chapter19/19-22.md)

<a id="part-06"></a>

## 第 6 篇　概率、信息与统计学习
> 两张试卷的正确率同为九成. 一名学生在新题上依然稳定，另一名只记住了题库. 为了看清两者差别，我们要把抽到哪份试卷、答案提供多少信息、模型从有限样本学到了什么分别写进数学式子里.

### 第 20 章　概率与统计学习

- [20.1　随机变量](part06-probability-statistics/chapter20/20-01.md)
- [20.2　联合分布与变换](part06-probability-statistics/chapter20/20-02.md)
- [20.3　分布](part06-probability-statistics/chapter20/20-03.md)
- [20.4　指数族](part06-probability-statistics/chapter20/20-04.md)
- [20.5　统计学](part06-probability-statistics/chapter20/20-05.md)
- [20.6　最大似然](part06-probability-statistics/chapter20/20-06.md)
- [20.7　隐变量、EM与ELBO](part06-probability-statistics/chapter20/20-07.md)
- [20.8　贝叶斯计算](part06-probability-statistics/chapter20/20-08.md)
- [20.9　集中不等式](part06-probability-statistics/chapter20/20-09.md)
- [20.10　一致收敛与泛化](part06-probability-statistics/chapter20/20-10.md)
- [20.11　朴素Bayes](part06-probability-statistics/chapter20/20-11.md)
- [20.12　延伸阅读](part06-probability-statistics/chapter20/20-12.md)

### 第 21 章　信息论与散度

- [21.1　熵、交叉熵与KL散度](part06-probability-statistics/chapter21/21-01.md)
- [21.2　编码、压缩与困惑度](part06-probability-statistics/chapter21/21-02.md)
- [21.3　$`f`$散度](part06-probability-statistics/chapter21/21-03.md)
- [21.4　检验函数与传输](part06-probability-statistics/chapter21/21-04.md)
- [21.5　基于得分的比较](part06-probability-statistics/chapter21/21-05.md)
- [21.6　互信息](part06-probability-statistics/chapter21/21-06.md)
- [21A　潜变量建模与率失真理论](part06-probability-statistics/chapter21/21-07.md)
- [21A.1　隐变量的联合分布与观测似然](part06-probability-statistics/chapter21/21-08.md)
- [21A.2　变分下界与摊销推断](part06-probability-statistics/chapter21/21-09.md)
- [21A.3　随机梯度估计与重参数化](part06-probability-statistics/chapter21/21-10.md)
- [21A.4　互信息与后验坍缩](part06-probability-statistics/chapter21/21-11.md)
- [21A.5　重要性加权与梯度信噪比](part06-probability-statistics/chapter21/21-12.md)
- [21A.6　率失真函数与编码代价](part06-probability-statistics/chapter21/21-13.md)
- [21A.7　向量量化与直通估计](part06-probability-statistics/chapter21/21-14.md)
- [21A.8　离散码本和熵编码](part06-probability-statistics/chapter21/21-15.md)
- [21A.9　可逆变换与连续密度](part06-probability-statistics/chapter21/21-16.md)
- [拓展阅读文献](part06-probability-statistics/chapter21/21-17.md)
- [21.7　估计互信息](part06-probability-statistics/chapter21/21-18.md)
- [21.8　进一步阅读](part06-probability-statistics/chapter21/21-19.md)
- [21.A　专题文献](part06-probability-statistics/chapter21/21-20.md)

### 第 22 章　深度网络的表达、优化与泛化

- [22.1　分段线性网络能表示什么](part06-probability-statistics/chapter22/22-01.md)
- [22.2　深度、宽度与逼近误差](part06-probability-statistics/chapter22/22-02.md)
- [22.3　梯度下降的隐式偏好](part06-probability-statistics/chapter22/22-03.md)
- [22.4　无限宽极限与神经切线核](part06-probability-statistics/chapter22/22-04.md)
- [22.5　特征学习、惰性训练与缩放律](part06-probability-statistics/chapter22/22-05.md)
- [22.6　插值、双下降与噪声方向](part06-probability-statistics/chapter22/22-06.md)
- [22.7　从理论结论到可检验预测](part06-probability-statistics/chapter22/22-07.md)
- [22.A　习题](part06-probability-statistics/chapter22/22-08.md)
- [22.B　习题解答](part06-probability-statistics/chapter22/22-09.md)
- [22.C　本章参考文献](part06-probability-statistics/chapter22/22-10.md)
- [22.D　专题文献](part06-probability-statistics/chapter22/22-11.md)

<a id="part-07"></a>

## 第 7 篇　结构化推断与不确定性
> 一排传感器里有两个暂时没有读数. 能不能用其余位置补全？如果只能再测一个位置，该到哪里去？图模型描述哪些变量直接相关，高斯过程描述函数值怎样共同变化，最后还得决定预测不够可靠时该怎样行动.

### 第 23 章　概率图模型与结构化推断

- [23.1　从条件独立到有向图](part07-structured-inference/chapter23/23-01.md)
- [23.2　无向图、势函数与配分函数](part07-structured-inference/chapter23/23-02.md)
- [23.3　因子图与变量消元](part07-structured-inference/chapter23/23-03.md)
- [23.4　树上的消息传递](part07-structured-inference/chapter23/23-04.md)
- [23.5　隐马尔可夫模型与神经条件随机场](part07-structured-inference/chapter23/23-05.md)
- [23.6　从精确推断到近似推断](part07-structured-inference/chapter23/23-06.md)
- [23.7　神经网络怎样参数化结构化模型](part07-structured-inference/chapter23/23-07.md)
- [23.A　习题](part07-structured-inference/chapter23/23-08.md)
- [23.B　习题解答](part07-structured-inference/chapter23/23-09.md)
- [23.C　本章参考文献](part07-structured-inference/chapter23/23-10.md)
- [23.D　专题文献](part07-structured-inference/chapter23/23-11.md)

### 第 24 章　高斯过程

- [24.1　高斯过程入门](part07-structured-inference/chapter24/24-01.md)
- [24.2　高斯过程先验](part07-structured-inference/chapter24/24-02.md)
- [24.3　高斯过程推断](part07-structured-inference/chapter24/24-03.md)
- [24.A　专题文献](part07-structured-inference/chapter24/24-04.md)

### 第 25 章　预测不确定性与风险决策

- [25.1　数据噪声与认知不确定性](part07-structured-inference/chapter25/25-01.md)
- [25.2　异方差回归与预测分布](part07-structured-inference/chapter25/25-02.md)
- [25.3　贝叶斯神经网络与后验预测](part07-structured-inference/chapter25/25-03.md)
- [25.4　深度集成、分歧与共同错误](part07-structured-inference/chapter25/25-04.md)
- [25.5　概率校准、分箱与决策风险](part07-structured-inference/chapter25/25-05.md)
- [25.6　保形预测的边际覆盖与时间依赖](part07-structured-inference/chapter25/25-06.md)
- [25.7　分布外检测、选择性预测与人工复核](part07-structured-inference/chapter25/25-07.md)
- [25.A　习题](part07-structured-inference/chapter25/25-08.md)
- [25.B　习题解答](part07-structured-inference/chapter25/25-09.md)
- [25.C　本章参考文献](part07-structured-inference/chapter25/25-10.md)
- [25.D　专题文献](part07-structured-inference/chapter25/25-11.md)

<a id="part-08"></a>

## 第 8 篇　强化学习与控制
> 第一次进入迷宫时没有正确走法的标签. 走错一步要到很久以后才知道，走过一次的道路又会改变下一次的选择. 从一张能写下全部状态的小表开始，逐步把它换成可以处理图像和长序列的网络.

### 第 26 章　强化学习

- [26.A　资源与延伸阅读](part08-reinforcement-control/chapter26/26-01.md)
- [26.1　马尔可夫决策过程](part08-reinforcement-control/chapter26/26-02.md)
- [26.2　动态规划](part08-reinforcement-control/chapter26/26-03.md)
- [26.3　时序差分学习](part08-reinforcement-control/chapter26/26-04.md)
- [26.4　探索](part08-reinforcement-control/chapter26/26-05.md)
- [26.5　从示范学习](part08-reinforcement-control/chapter26/26-06.md)
- [26.6　最优控制、LQR与模型预测控制](part08-reinforcement-control/chapter26/26-07.md)
- [26.7　策略梯度](part08-reinforcement-control/chapter26/26-08.md)
- [26.8　基线与方差缩减](part08-reinforcement-control/chapter26/26-09.md)
- [26.9　强化学习中的函数逼近](part08-reinforcement-control/chapter26/26-10.md)

### 第 27 章　深度强化学习

- [27.1　行动者—评判器方法与多步回报](part08-reinforcement-control/chapter27/27-01.md)
- [27.2　信赖域与近端策略优化](part08-reinforcement-control/chapter27/27-02.md)
- [27.3　KL 正则化策略优化](part08-reinforcement-control/chapter27/27-03.md)
- [27.4　深度Q网络](part08-reinforcement-control/chapter27/27-04.md)
- [27.5　软行动者—评判器](part08-reinforcement-control/chapter27/27-05.md)
- [27.6　学习模型与规划](part08-reinforcement-control/chapter27/27-06.md)
- [27.7　离线强化学习](part08-reinforcement-control/chapter27/27-07.md)
- [27.8　序列生成的强化学习](part08-reinforcement-control/chapter27/27-08.md)
- [27.9　扩展阅读](part08-reinforcement-control/chapter27/27-09.md)

<a id="part-09"></a>

## 第 9 篇　从使用语言模型到预训练
> 一位编辑发现，同一模型对一道题有时答对，有时会引用一条根本不存在的记录. 我们先把它当作可以观测的系统，检查提示、答案概率和检索证据. 再回到训练端，追查哪些字节被选入了哪一次更新.

### 第 28 章　使用预训练语言模型

- [28.A　资源与延伸阅读](part09-language-models/chapter28/28-01.md)
- [28.1　借助Hugging Face使用预训练模型](part09-language-models/chapter28/28-02.md)
- [28.2　在本书代码中运行发布的检查点](part09-language-models/chapter28/28-03.md)
- [28.3　提示与上下文学习](part09-language-models/chapter28/28-04.md)
- [28.4　语言模型评分](part09-language-models/chapter28/28-05.md)
- [28.5　评测套件、评判者与误差条](part09-language-models/chapter28/28-06.md)
- [28.6　可解释性](part09-language-models/chapter28/28-07.md)
- [28.7　API背后的模型](part09-language-models/chapter28/28-08.md)
- [28.B　专题文献](part09-language-models/chapter28/28-09.md)

### 第 29 章　编码器、嵌入与检索

- [29.A　资源与延伸阅读](part09-language-models/chapter29/29-01.md)
- [29.1　词嵌入](part09-language-models/chapter29/29-02.md)
- [29.2　预训练编码器](part09-language-models/chapter29/29-03.md)
- [29.3　通过对比训练学习文本嵌入](part09-language-models/chapter29/29-04.md)
- [29.4　稀疏、稠密与近似检索](part09-language-models/chapter29/29-05.md)
- [29A　嵌入空间的几何与检索](part09-language-models/chapter29/29-06.md)
- [29A.1　内积、余弦与欧氏距离](part09-language-models/chapter29/29-07.md)
- [29A.2　向量集中与各向异性](part09-language-models/chapter29/29-08.md)
- [29A.3　白化变换与谱截断](part09-language-models/chapter29/29-09.md)
- [29A.4　对比损失与正负例构造](part09-language-models/chapter29/29-10.md)
- [29A.5　负样本数量与梯度权重](part09-language-models/chapter29/29-11.md)
- [29A.6　梯度缓存与跨批比较](part09-language-models/chapter29/29-12.md)
- [29A.7　嵌入维数对排序能力的限制](part09-language-models/chapter29/29-13.md)
- [29A.8　近似近邻搜索与图遍历](part09-language-models/chapter29/29-14.md)
- [29A.9　召回率、重排与任务效用](part09-language-models/chapter29/29-15.md)
- [拓展阅读文献](part09-language-models/chapter29/29-16.md)
- [29.5　检索增强生成](part09-language-models/chapter29/29-17.md)
- [29.6　检索增强生成的失败与修复](part09-language-models/chapter29/29-18.md)
- [29.7　延伸阅读](part09-language-models/chapter29/29-19.md)
- [29.B　专题文献](part09-language-models/chapter29/29-20.md)

### 第 30 章　语言模型的数据

- [30.A　资源与延伸阅读](part09-language-models/chapter30/30-01.md)
- [30.1　从网络爬取数据中提取文档](part09-language-models/chapter30/30-02.md)
- [30.2　质量过滤](part09-language-models/chapter30/30-03.md)
- [30.3　去重与去污染](part09-language-models/chapter30/30-04.md)
- [30.4　数据混合](part09-language-models/chapter30/30-05.md)
- [30.5　合成与改写数据](part09-language-models/chapter30/30-06.md)
- [30.6　规模化词元化器](part09-language-models/chapter30/30-07.md)
- [30.B　专题文献](part09-language-models/chapter30/30-08.md)

### 第 31 章　预训练

- [31.A　资源与延伸阅读](part09-language-models/chapter31/31-01.md)
- [31.1　预训练的数据路径](part09-language-models/chapter31/31-02.md)
- [31.2　参考预训练运行](part09-language-models/chapter31/31-03.md)
- [31.3　低精度训练](part09-language-models/chapter31/31-04.md)
- [31.4　持续预训练与中期训练](part09-language-models/chapter31/31-05.md)
- [31.5　长上下文训练](part09-language-models/chapter31/31-06.md)
- [31.6　超出计算最优点的训练预算](part09-language-models/chapter31/31-07.md)
- [31.B　专题文献](part09-language-models/chapter31/31-08.md)

<a id="part-10"></a>

## 第 10 篇　训练硬件与分布式并行
> 一张卡装不下一个训练步，换成八张卡是不是就够了？先给参数、梯度、中间激活和优化器状态分别记账，再沿着一次跨机通信看它们在何时、以什么粒度出现. 容量问题解决以后，通信可能刚好落在最长的等待路径上.

### 第 32 章　训练与推理硬件

- [32.A　资源与延伸阅读](part10-hardware-parallel/chapter32/32-01.md)
- [32.1　加速器设计](part10-hardware-parallel/chapter32/32-02.md)
- [32.2　核函数、分块与融合](part10-hardware-parallel/chapter32/32-03.md)
- [32.3　训练、预填充与解码工作负载](part10-hardware-parallel/chapter32/32-04.md)
- [32.4　内存与存储层级](part10-hardware-parallel/chapter32/32-05.md)
- [32.5　服务器内部的数据路径](part10-hardware-parallel/chapter32/32-06.md)
- [32.6　纵向扩展域与横向扩展网络](part10-hardware-parallel/chapter32/32-07.md)
- [32.7　大规模集合通信](part10-hardware-parallel/chapter32/32-08.md)
- [32.8　能耗、功率与成本](part10-hardware-parallel/chapter32/32-09.md)
- [32.B　专题文献](part10-hardware-parallel/chapter32/32-10.md)

### 第 33 章　超越单节点的并行

- [33.1　多节点作业与挂起诊断](part10-hardware-parallel/chapter33/33-01.md)
- [33.2　大规模分片数据并行](part10-hardware-parallel/chapter33/33-02.md)
- [33.3　张量并行与序列并行](part10-hardware-parallel/chapter33/33-03.md)
- [33.4　流水线并行](part10-hardware-parallel/chapter33/33-04.md)
- [33.5　上下文并行](part10-hardware-parallel/chapter33/33-05.md)
- [33.6　专家并行](part10-hardware-parallel/chapter33/33-06.md)
- [33.7　组合并行与拓扑](part10-hardware-parallel/chapter33/33-07.md)
- [33.8　分布式运行的性能剖析与性能调试](part10-hardware-parallel/chapter33/33-08.md)
- [33.9　大规模检查点](part10-hardware-parallel/chapter33/33-09.md)
- [33.10　故障、弹性与有效吞吐量](part10-hardware-parallel/chapter33/33-10.md)
- [33.A　本章回顾](part10-hardware-parallel/chapter33/33-11.md)
- [33.B　练习解答与提示](part10-hardware-parallel/chapter33/33-12.md)
- [33.D　本章参考文献](part10-hardware-parallel/chapter33/33-13.md)
- [33.E　专题文献](part10-hardware-parallel/chapter33/33-14.md)

<a id="part-11"></a>

## 第 11 篇　从示范、偏好与验证中学习
> 一道数学题可以给出标准解，可以让人比较两种解法，也可以只核验最后的答案. 这三种反馈监督的量不同. 先把有参考答案的词元找准，再讨论怎样用偏好和验证器训练，以及能否把多次尝试换来的好答案教给更小的模型.

### 第 34 章　微调

- [34.1　全量微调](part11-preference-verification/chapter34/34-01.md)
- [34.2　有监督指令微调](part11-preference-verification/chapter34/34-02.md)
- [34.3　指令数据](part11-preference-verification/chapter34/34-03.md)
- [34.4　低秩适应](part11-preference-verification/chapter34/34-04.md)
- [34.5　量化微调](part11-preference-verification/chapter34/34-05.md)
- [34.6　大规模微调与工具链](part11-preference-verification/chapter34/34-06.md)
- [34.7　合并与能力保留](part11-preference-verification/chapter34/34-07.md)
- [34.A　本章回顾](part11-preference-verification/chapter34/34-08.md)
- [34.B　练习解答与提示](part11-preference-verification/chapter34/34-09.md)
- [34.D　本章参考文献](part11-preference-verification/chapter34/34-10.md)
- [34.E　专题文献](part11-preference-verification/chapter34/34-11.md)

### 第 35 章　偏好优化与强化学习

- [35.1　奖励模型](part11-preference-verification/chapter35/35-01.md)
- [35.2　语言模型规模下使用 PPO 的 RLHF](part11-preference-verification/chapter35/35-02.md)
- [35.3　直接偏好优化及其变体](part11-preference-verification/chapter35/35-03.md)
- [35.4　使用可验证奖励的强化学习](part11-preference-verification/chapter35/35-04.md)
- [35.5　强化学习训练系统](part11-preference-verification/chapter35/35-05.md)
- [35.6　奖励过度优化](part11-preference-verification/chapter35/35-06.md)
- [35.7　安全评估与红队测试](part11-preference-verification/chapter35/35-07.md)
- [35.8　延伸阅读](part11-preference-verification/chapter35/35-08.md)
- [35.A　本章回顾](part11-preference-verification/chapter35/35-09.md)
- [35.B　练习解答与提示](part11-preference-verification/chapter35/35-10.md)
- [35.D　本章参考文献](part11-preference-verification/chapter35/35-11.md)
- [35.E　专题文献](part11-preference-verification/chapter35/35-12.md)

### 第 36 章　蒸馏与推理

- [36.1　知识蒸馏](part11-preference-verification/chapter36/36-01.md)
- [36.2　同策略蒸馏](part11-preference-verification/chapter36/36-02.md)
- [36.3　训练推理模型](part11-preference-verification/chapter36/36-03.md)
- [36.4　验证器与过程监督](part11-preference-verification/chapter36/36-04.md)
- [36.5　并行测试时计算](part11-preference-verification/chapter36/36-05.md)
- [36.6　顺序与自适应测试时计算](part11-preference-verification/chapter36/36-06.md)
- [36.A　本章回顾](part11-preference-verification/chapter36/36-07.md)
- [36.B　练习解答与提示](part11-preference-verification/chapter36/36-08.md)
- [36.D　本章参考文献](part11-preference-verification/chapter36/36-09.md)
- [36.E　专题文献](part11-preference-verification/chapter36/36-10.md)

<a id="part-12"></a>

## 第 12 篇　压缩、推理与架构权衡
> 一行回复出现在屏幕前，机器先读提示，再反复生成词元. 每次都要读权重和历史状态，旁边还有别人的请求. 沿这条路径从表示精度走到单步计算、服务调度，再把瓶颈带回模型设计中.

### 第 37 章　模型压缩

- [37.1　推理量化](part12-compression-inference/chapter37/37-01.md)
- [37.2　激活离群值与等价缩放](part12-compression-inference/chapter37/37-02.md)
- [37.3　基于重构的量化](part12-compression-inference/chapter37/37-03.md)
- [37.4　旋转与非相干性](part12-compression-inference/chapter37/37-04.md)
- [37.5　量化感知训练与原生低比特格式](part12-compression-inference/chapter37/37-05.md)
- [37.6　剪枝与稀疏性](part12-compression-inference/chapter37/37-06.md)
- [37.7　延伸阅读](part12-compression-inference/chapter37/37-07.md)
- [37.A　本章回顾](part12-compression-inference/chapter37/37-08.md)
- [37.B　练习解答与提示](part12-compression-inference/chapter37/37-09.md)
- [37.D　本章参考文献](part12-compression-inference/chapter37/37-10.md)
- [37.E　专题文献](part12-compression-inference/chapter37/37-11.md)

### 第 38 章　高效推理

- [38.1　单块 GPU 上的快速解码器](part12-compression-inference/chapter38/38-01.md)
- [38.2　解码注意力核函数](part12-compression-inference/chapter38/38-02.md)
- [38.3　确定性与小批量不变推理](part12-compression-inference/chapter38/38-03.md)
- [38.4　推测解码](part12-compression-inference/chapter38/38-04.md)
- [38.5　草稿模型与多词元预测](part12-compression-inference/chapter38/38-05.md)
- [38.6　KV 缓存量化](part12-compression-inference/chapter38/38-06.md)
- [38.7　KV 缓存逐出与选择性读取](part12-compression-inference/chapter38/38-07.md)
- [38.8　CPU 与设备上的推理](part12-compression-inference/chapter38/38-08.md)
- [38.A　本章回顾](part12-compression-inference/chapter38/38-09.md)
- [38.B　练习解答与提示](part12-compression-inference/chapter38/38-10.md)
- [38.D　本章参考文献](part12-compression-inference/chapter38/38-11.md)
- [38.E　专题文献](part12-compression-inference/chapter38/38-12.md)

### 第 39 章　推理服务系统

- [39.1　工作负载与服务目标](part12-compression-inference/chapter39/39-01.md)
- [39.2　连续批处理与分块预填充](part12-compression-inference/chapter39/39-02.md)
- [39.3　分页 KV 内存](part12-compression-inference/chapter39/39-03.md)
- [39.4　前缀缓存与共享前缀工作负载](part12-compression-inference/chapter39/39-04.md)
- [39.5　过载情况下的调度](part12-compression-inference/chapter39/39-05.md)
- [39.6　KV 缓存卸载、存储与前缀感知路由](part12-compression-inference/chapter39/39-06.md)
- [39.7　推理服务的张量并行与专家并行](part12-compression-inference/chapter39/39-07.md)
- [39.8　预填充与解码分离](part12-compression-inference/chapter39/39-08.md)
- [39.9　为多个适配器提供服务](part12-compression-inference/chapter39/39-09.md)
- [39.A　本章回顾](part12-compression-inference/chapter39/39-10.md)
- [39.B　练习解答与提示](part12-compression-inference/chapter39/39-11.md)
- [39.D　本章参考文献](part12-compression-inference/chapter39/39-12.md)
- [39.E　专题文献](part12-compression-inference/chapter39/39-13.md)

### 第 40 章　进阶架构

- [40.1　架构配置](part12-compression-inference/chapter40/40-01.md)
- [40.2　大规模混合专家设计](part12-compression-inference/chapter40/40-02.md)
- [40.3　潜在注意力与跨层 KV 共享](part12-compression-inference/chapter40/40-03.md)
- [40.4　softmax 注意力的改进](part12-compression-inference/chapter40/40-04.md)
- [40.5　学习式稀疏注意力](part12-compression-inference/chapter40/40-05.md)
- [40.6　大规模混合模型](part12-compression-inference/chapter40/40-06.md)
- [40.7　跨深度的残差流](part12-compression-inference/chapter40/40-07.md)
- [40.8　延伸阅读](part12-compression-inference/chapter40/40-08.md)
- [40.A　本章回顾](part12-compression-inference/chapter40/40-09.md)
- [40.B　练习解答与提示](part12-compression-inference/chapter40/40-10.md)
- [40.D　本章参考文献](part12-compression-inference/chapter40/40-11.md)
- [40.E　专题文献](part12-compression-inference/chapter40/40-12.md)

<a id="part-13"></a>

## 第 13 篇　智能体与可验证推理
> 编辑把一张勘误单交给助手. 助手找到了旧版手册、提出更正，另一位助手却发现新版换了计量单位. 这件小事足以把谁在调用工具、哪些证据仍然有效、谁能决定交付，以及怎样验证结果一一分开.

### 第 41 章　智能体与工具使用

- [41.1　工具调用](part13-agents-reasoning/chapter41/41-01.md)
- [41.2　结构化输出与约束解码](part13-agents-reasoning/chapter41/41-02.md)
- [41.3　智能体循环与执行框架](part13-agents-reasoning/chapter41/41-03.md)
- [41.4　用强化学习训练智能体](part13-agents-reasoning/chapter41/41-04.md)
- [41.5　智能体评估与安全保障](part13-agents-reasoning/chapter41/41-05.md)
- [41.A　本章回顾](part13-agents-reasoning/chapter41/41-06.md)
- [41.B　练习解答与提示](part13-agents-reasoning/chapter41/41-07.md)
- [41.D　本章参考文献](part13-agents-reasoning/chapter41/41-08.md)
- [41.E　专题文献](part13-agents-reasoning/chapter41/41-09.md)
- [41.F　从工具调用到任务协作](part13-agents-reasoning/chapter41/41-10.md)

### 第 42 章　检索、上下文与长期记忆

- [42.1　把问题变成可查证的证据需求](part13-agents-reasoning/chapter42/42-01.md)
- [42.2　从文档、分块到索引](part13-agents-reasoning/chapter42/42-02.md)
- [42.3　稀疏检索、稠密检索与混合排序](part13-agents-reasoning/chapter42/42-03.md)
- [42.4　重排、上下文选择与引文归属](part13-agents-reasoning/chapter42/42-04.md)
- [42.5　多跳检索与主动取证](part13-agents-reasoning/chapter42/42-05.md)
- [42A　检索决策与最优停止](part13-agents-reasoning/chapter42/42-06.md)
- [42A.1　检索命中与证据充分性](part13-agents-reasoning/chapter42/42-07.md)
- [42A.2　信息价值与停止规则](part13-agents-reasoning/chapter42/42-08.md)
- [42A.3　离线策略评估与选择偏差](part13-agents-reasoning/chapter42/42-09.md)
- [42A.4　重复尝试的成功率与可靠性](part13-agents-reasoning/chapter42/42-10.md)
- [拓展阅读文献](part13-agents-reasoning/chapter42/42-11.md)
- [42.6　工作记忆、情景记忆与技能](part13-agents-reasoning/chapter42/42-12.md)
- [42.7　写入、更新、遗忘与记忆评估](part13-agents-reasoning/chapter42/42-13.md)
- [42.A　本章回顾](part13-agents-reasoning/chapter42/42-14.md)
- [42.B　练习解答与提示](part13-agents-reasoning/chapter42/42-15.md)
- [42.D　本章参考文献](part13-agents-reasoning/chapter42/42-16.md)
- [42.E　专题文献](part13-agents-reasoning/chapter42/42-17.md)

### 第 43 章　多智能体协作

- [43.1　何时需要多个智能体](part13-agents-reasoning/chapter43/43-01.md)
- [43.2　工作流、委派与任务图](part13-agents-reasoning/chapter43/43-02.md)
- [43.3　通信、共享状态与冲突](part13-agents-reasoning/chapter43/43-03.md)
- [43.4　并行探索、辩论与决策](part13-agents-reasoning/chapter43/43-04.md)
- [43.5　异构角色、路由与代价](part13-agents-reasoning/chapter43/43-05.md)
- [43.6　长任务中的同步与恢复](part13-agents-reasoning/chapter43/43-06.md)
- [43.7　团队评估与失败归因](part13-agents-reasoning/chapter43/43-07.md)
- [43.A　本章回顾](part13-agents-reasoning/chapter43/43-08.md)
- [43.B　练习解答与提示](part13-agents-reasoning/chapter43/43-09.md)
- [43.D　本章参考文献](part13-agents-reasoning/chapter43/43-10.md)
- [43.E　专题文献](part13-agents-reasoning/chapter43/43-11.md)

### 第 44 章　智能体的搜索与自改进

- [44.1　从轨迹中提取反馈](part13-agents-reasoning/chapter44/44-01.md)
- [44.2　规划、树搜索与预算分配](part13-agents-reasoning/chapter44/44-02.md)
- [44.3　基于验证器的修订与反思](part13-agents-reasoning/chapter44/44-03.md)
- [44.4　优化提示、示例与模块](part13-agents-reasoning/chapter44/44-04.md)
- [44.5　从成功与失败中学习策略](part13-agents-reasoning/chapter44/44-05.md)
- [44.6　程序搜索、种群与开放式演化](part13-agents-reasoning/chapter44/44-06.md)
- [44.7　自改进何时应当停止](part13-agents-reasoning/chapter44/44-07.md)
- [44.A　本章回顾](part13-agents-reasoning/chapter44/44-08.md)
- [44.B　练习解答与提示](part13-agents-reasoning/chapter44/44-09.md)
- [44.D　本章参考文献](part13-agents-reasoning/chapter44/44-10.md)
- [44.E　专题文献](part13-agents-reasoning/chapter44/44-11.md)

### 第 45 章　智能体的评估与安全

- [45.1　任务、环境、轨迹与判据](part13-agents-reasoning/chapter45/45-01.md)
- [45.2　成功率、可靠性与成本](part13-agents-reasoning/chapter45/45-02.md)
- [45.3　从规则评分到模型裁判](part13-agents-reasoning/chapter45/45-03.md)
- [45.4　配对比较与统计不确定性](part13-agents-reasoning/chapter45/45-04.md)
- [45.5　长程任务、分布变化与数据污染](part13-agents-reasoning/chapter45/45-05.md)
- [45.6　权限、隐私与不可信上下文](part13-agents-reasoning/chapter45/45-06.md)
- [45.7　可审计的执行与人工接管](part13-agents-reasoning/chapter45/45-07.md)
- [45.8　综合设计与验收](part13-agents-reasoning/chapter45/45-08.md)
- [45.A　本章回顾](part13-agents-reasoning/chapter45/45-09.md)
- [45.B　练习解答与提示](part13-agents-reasoning/chapter45/45-10.md)
- [45.D　本章参考文献](part13-agents-reasoning/chapter45/45-11.md)
- [45.E　专题文献](part13-agents-reasoning/chapter45/45-12.md)

### 第 46 章　数学推理、形式验证与算法发现

- [46.1　从自然语言到形式陈述](part13-agents-reasoning/chapter46/46-01.md)
- [46.2　证明状态、检索与搜索](part13-agents-reasoning/chapter46/46-02.md)
- [46.3　AlphaGeometry 的辅助构造](part13-agents-reasoning/chapter46/46-03.md)
- [46.4　AlphaGeometry 2 与题目覆盖](part13-agents-reasoning/chapter46/46-04.md)
- [46.5　AlphaProof 与形式化奖励](part13-agents-reasoning/chapter46/46-05.md)
- [46.6　AlphaTensor 与等价算法](part13-agents-reasoning/chapter46/46-06.md)
- [46.7　AlphaDev、FunSearch 与程序评价](part13-agents-reasoning/chapter46/46-07.md)
- [46.8　验证器的边界与发现归属](part13-agents-reasoning/chapter46/46-08.md)
- [46.A　习题](part13-agents-reasoning/chapter46/46-09.md)
- [46.B　习题解答](part13-agents-reasoning/chapter46/46-10.md)
- [46.C　本章参考文献](part13-agents-reasoning/chapter46/46-11.md)
- [46.D　专题文献](part13-agents-reasoning/chapter46/46-12.md)

<a id="part-14"></a>

## 第 14 篇　表示学习、迁移与语言应用
> 把练习本上的一个手写数字搬到旧信封上. 字没有变，纸纹、颜色和笔迹全变了. 好的编码器要舍弃哪些差别？从重建原图开始，逐步减少标签，改变样本来源和任务顺序. 再看两种语言怎样共享表示，以及如何把一句话里的词还原成一条结构化记录.

### 第 47 章　自编码器与表示学习

- [47.1　线性自编码器与主成分子空间](part14-representation-transfer/chapter47/47-01.md)
- [47.2　从欠完备到过完备表示](part14-representation-transfer/chapter47/47-02.md)
- [47.3　去噪自编码器与缺损恢复](part14-representation-transfer/chapter47/47-03.md)
- [47.4　稀疏性、收缩性与局部结构](part14-representation-transfer/chapter47/47-04.md)
- [47.5　因素分离需要什么假设](part14-representation-transfer/chapter47/47-05.md)
- [47.6　向量量化与离散码本](part14-representation-transfer/chapter47/47-06.md)
- [47.7　重建、探测与表示迁移](part14-representation-transfer/chapter47/47-07.md)
- [47.A　习题](part14-representation-transfer/chapter47/47-08.md)
- [47.B　习题解答](part14-representation-transfer/chapter47/47-09.md)
- [47.C　本章参考文献](part14-representation-transfer/chapter47/47-10.md)
- [47.D　专题文献](part14-representation-transfer/chapter47/47-11.md)

### 第 48 章　自监督预训练与半监督学习

- [48.1　预训练、微调与线性探测](part14-representation-transfer/chapter48/48-01.md)
- [48.2　增强视图与正负样本](part14-representation-transfer/chapter48/48-02.md)
- [48.3　对比学习的批量与队列](part14-representation-transfer/chapter48/48-03.md)
- [48.4　从 BYOL、SimSiam 到 DINO 的自蒸馏](part14-representation-transfer/chapter48/48-04.md)
- [48.5　从 ViT 的 MAE 到卷积遮蔽预训练](part14-representation-transfer/chapter48/48-05.md)
- [48.6　聚类伪标签与半监督一致性](part14-representation-transfer/chapter48/48-06.md)
- [48.7　弱监督、主动学习与随机基线](part14-representation-transfer/chapter48/48-07.md)
- [48.8　跨任务迁移的验证](part14-representation-transfer/chapter48/48-08.md)
- [48.A　习题](part14-representation-transfer/chapter48/48-09.md)
- [48.B　习题解答](part14-representation-transfer/chapter48/48-10.md)
- [48.C　本章参考文献](part14-representation-transfer/chapter48/48-11.md)
- [48.D　专题文献](part14-representation-transfer/chapter48/48-12.md)

### 第 49 章　迁移学习、领域自适应与领域泛化

- [49.1　源域、目标域与标签可得性](part14-representation-transfer/chapter49/49-01.md)
- [49.2　冻结、微调与负迁移](part14-representation-transfer/chapter49/49-02.md)
- [49.3　从重加权到特征分布对齐](part14-representation-transfer/chapter49/49-03.md)
- [49.4　领域分类器与梯度反转](part14-representation-transfer/chapter49/49-04.md)
- [49.5　对齐何时损害分类](part14-representation-transfer/chapter49/49-05.md)
- [49.6　留域验证与预训练覆盖](part14-representation-transfer/chapter49/49-06.md)
- [49.7　测试时适应与失效回退](part14-representation-transfer/chapter49/49-07.md)
- [49.A　习题](part14-representation-transfer/chapter49/49-08.md)
- [49.B　习题解答](part14-representation-transfer/chapter49/49-09.md)
- [49.C　本章参考文献](part14-representation-transfer/chapter49/49-10.md)
- [49.D　专题文献](part14-representation-transfer/chapter49/49-11.md)

### 第 50 章　多任务、少样本与元学习

- [50.1　任务分布与跨任务划分](part14-representation-transfer/chapter50/50-01.md)
- [50.2　共享主干、多头预测与任务冲突](part14-representation-transfer/chapter50/50-02.md)
- [50.3　支持集、查询集与小样本评估](part14-representation-transfer/chapter50/50-03.md)
- [50.4　度量学习与原型网络](part14-representation-transfer/chapter50/50-04.md)
- [50.5　学习初始化与 MAML](part14-representation-transfer/chapter50/50-05.md)
- [50.6　一阶近似与 Reptile](part14-representation-transfer/chapter50/50-06.md)
- [50.7　元学习、预训练与上下文示例](part14-representation-transfer/chapter50/50-07.md)
- [50.A　习题](part14-representation-transfer/chapter50/50-08.md)
- [50.B　习题解答](part14-representation-transfer/chapter50/50-09.md)
- [50.C　本章参考文献](part14-representation-transfer/chapter50/50-10.md)
- [50.D　专题文献](part14-representation-transfer/chapter50/50-11.md)

### 第 51 章　持续学习、能力保持与数据遗忘

- [51.1　任务增量、类别增量与数据流](part14-representation-transfer/chapter51/51-01.md)
- [51.2　准确率矩阵与遗忘量](part14-representation-transfer/chapter51/51-02.md)
- [51.3　前向迁移与后向迁移](part14-representation-transfer/chapter51/51-03.md)
- [51.4　回放、记忆容量与计算预算](part14-representation-transfer/chapter51/51-04.md)
- [51.5　参数重要性与正则化](part14-representation-transfer/chapter51/51-05.md)
- [51.6　参数隔离、适配器与动态扩展](part14-representation-transfer/chapter51/51-06.md)
- [51.7　持续预训练与低秩增量](part14-representation-transfer/chapter51/51-07.md)
- [51.8　有意删除与机器遗忘](part14-representation-transfer/chapter51/51-08.md)
- [51.A　习题](part14-representation-transfer/chapter51/51-09.md)
- [51.B　习题解答](part14-representation-transfer/chapter51/51-10.md)
- [51.C　本章参考文献](part14-representation-transfer/chapter51/51-11.md)
- [51.D　专题文献](part14-representation-transfer/chapter51/51-12.md)

### 第 52 章　神经机器翻译与多语学习

- [52.1　从固定向量到软对齐](part14-representation-transfer/chapter52/52-01.md)
- [52.2　子词、罕见词与共享词表](part14-representation-transfer/chapter52/52-02.md)
- [52.3　多语去噪预训练与迁移](part14-representation-transfer/chapter52/52-03.md)
- [52.4　低资源语言与 NLLB](part14-representation-transfer/chapter52/52-04.md)
- [52.5　解码、长句和篇章一致性](part14-representation-transfer/chapter52/52-05.md)
- [52.6　BLEU、chrF 与 COMET 的分歧](part14-representation-transfer/chapter52/52-06.md)
- [52.7　人工评审与指标复核](part14-representation-transfer/chapter52/52-07.md)
- [52.8　从 WMT 共享任务看评测更新](part14-representation-transfer/chapter52/52-08.md)
- [52.A　习题](part14-representation-transfer/chapter52/52-09.md)
- [52.B　习题解答](part14-representation-transfer/chapter52/52-10.md)
- [52.C　本章参考文献](part14-representation-transfer/chapter52/52-11.md)
- [52.D　专题文献](part14-representation-transfer/chapter52/52-12.md)

### 第 53 章　结构化预测与信息抽取

- [53.1　实体标注、字符偏移与记录模式](part14-representation-transfer/chapter53/53-01.md)
- [53.2　线性链条件随机场与全局解码](part14-representation-transfer/chapter53/53-02.md)
- [53.3　不完整标注下的边缘似然](part14-representation-transfer/chapter53/53-03.md)
- [53.4　半马尔可夫模型与片段分割](part14-representation-transfer/chapter53/53-04.md)
- [53.5　跨度评分、嵌套实体与非连续片段](part14-representation-transfer/chapter53/53-05.md)
- [53.6　关系抽取与论元配对](part14-representation-transfer/chapter53/53-06.md)
- [53.7　事件抽取和高阶依赖](part14-representation-transfer/chapter53/53-07.md)
- [53.8　跨页证据对齐与文档级抽取](part14-representation-transfer/chapter53/53-08.md)
- [53.9　匹配规则与端到端误差分析](part14-representation-transfer/chapter53/53-09.md)
- [53.B　本章回顾](part14-representation-transfer/chapter53/53-10.md)
- [53.C　练习解答与提示](part14-representation-transfer/chapter53/53-11.md)
- [53.D　本章参考文献](part14-representation-transfer/chapter53/53-12.md)
- [53.E　专题文献](part14-representation-transfer/chapter53/53-13.md)

<a id="part-15"></a>

## 第 15 篇　图、推荐与结构化数据
> 同一笔订单，可以画成顾客和商品之间的一条边，也可以写成表格的一行或某天序列中的一个数. 三种表示保留的关系不同，能拿来做测试的样本也不同. 先把允许改变的顺序弄清，再谈预测.

### 第 54 章　图神经网络与关系学习

- [54.1　图、关系类型与监督单位](part15-graph-recommendation/chapter54/54-01.md)
- [54.2　邻接表示、稀疏存储与批处理](part15-graph-recommendation/chapter54/54-02.md)
- [54.3　消息、聚合与节点更新](part15-graph-recommendation/chapter54/54-03.md)
- [54.4　图卷积与归一化](part15-graph-recommendation/chapter54/54-04.md)
- [54.5　GraphSAGE、图注意力与采样](part15-graph-recommendation/chapter54/54-05.md)
- [54.6　从节点到整图的读出](part15-graph-recommendation/chapter54/54-06.md)
- [54.7　表达能力、过平滑与长程信息](part15-graph-recommendation/chapter54/54-07.md)
- [54.8　异配、负例与图数据划分](part15-graph-recommendation/chapter54/54-08.md)
- [54.9　从局部消息到 Graphormer 与 GraphGPS](part15-graph-recommendation/chapter54/54-09.md)
- [54.10　位置编码、谱基与对称性](part15-graph-recommendation/chapter54/54-10.md)
- [54.11　多关系图与知识图谱补全](part15-graph-recommendation/chapter54/54-11.md)
- [54.12　跨图推断与零样本泛化](part15-graph-recommendation/chapter54/54-12.md)
- [54.A　习题](part15-graph-recommendation/chapter54/54-13.md)
- [54.B　习题解答](part15-graph-recommendation/chapter54/54-14.md)
- [54.C　本章参考文献](part15-graph-recommendation/chapter54/54-15.md)
- [54.D　专题文献](part15-graph-recommendation/chapter54/54-16.md)

### 第 55 章　几何深度学习与等变网络

- [55.1　对称性、群作用与表示](part15-graph-recommendation/chapter55/55-01.md)
- [55.2　不变读出与等变中间层](part15-graph-recommendation/chapter55/55-02.md)
- [55.3　PointNet、PointNet++ 与无序点集](part15-graph-recommendation/chapter55/55-03.md)
- [55.4　标量、向量与等变消息](part15-graph-recommendation/chapter55/55-04.md)
- [55.5　旋转、反射与四点手性](part15-graph-recommendation/chapter55/55-05.md)
- [55.6　张量特征与等变注意力](part15-graph-recommendation/chapter55/55-06.md)
- [55.7　几何一致性与数值检验](part15-graph-recommendation/chapter55/55-07.md)
- [55.A　习题](part15-graph-recommendation/chapter55/55-08.md)
- [55.B　习题解答](part15-graph-recommendation/chapter55/55-09.md)
- [55.C　本章参考文献](part15-graph-recommendation/chapter55/55-10.md)
- [55.D　专题文献](part15-graph-recommendation/chapter55/55-11.md)

### 第 56 章　推荐系统

- [56.1　推荐系统概述](part15-graph-recommendation/chapter56/56-01.md)
- [56.2　MovieLens 数据集](part15-graph-recommendation/chapter56/56-02.md)
- [56.3　矩阵分解](part15-graph-recommendation/chapter56/56-03.md)
- [56.4　AutoRec：用自编码器预测评分](part15-graph-recommendation/chapter56/56-04.md)
- [56.5　推荐系统的个性化排序](part15-graph-recommendation/chapter56/56-05.md)
- [56.6　用于个性化排序的神经协同过滤](part15-graph-recommendation/chapter56/56-06.md)
- [56.7　序列感知推荐系统](part15-graph-recommendation/chapter56/56-07.md)
- [56.8　使用丰富特征的推荐系统](part15-graph-recommendation/chapter56/56-08.md)
- [56.9　分解机](part15-graph-recommendation/chapter56/56-09.md)
- [56.10　深度分解机](part15-graph-recommendation/chapter56/56-10.md)
- [56.A　专题文献](part15-graph-recommendation/chapter56/56-11.md)

### 第 57 章　现代推荐、排序与生成式检索

- [57.1　从海量物品到候选与排序](part15-graph-recommendation/chapter57/57-01.md)
- [57.2　稀疏特征交互与 DLRM](part15-graph-recommendation/chapter57/57-02.md)
- [57.3　用户与物品的二部图](part15-graph-recommendation/chapter57/57-03.md)
- [57.4　从 Caser 到 SASRec 和 BERT4Rec](part15-graph-recommendation/chapter57/57-04.md)
- [57.5　TIGER 的语义标识符与生成式检索](part15-graph-recommendation/chapter57/57-05.md)
- [57.6　HSTU 与行为序列的规模化](part15-graph-recommendation/chapter57/57-06.md)
- [57.7　采样评测与强基线](part15-graph-recommendation/chapter57/57-07.md)
- [57.8　曝光偏差与长期反馈](part15-graph-recommendation/chapter57/57-08.md)
- [57.A　习题](part15-graph-recommendation/chapter57/57-09.md)
- [57.B　习题解答](part15-graph-recommendation/chapter57/57-10.md)
- [57.C　本章参考文献](part15-graph-recommendation/chapter57/57-11.md)
- [57.D　专题文献](part15-graph-recommendation/chapter57/57-12.md)

### 第 58 章　表格数据、不平衡分类与稀有事件

- [58.1　行、列、实体和业务时间](part15-graph-recommendation/chapter58/58-01.md)
- [58.2　连续变量、类别特征与缺失指示](part15-graph-recommendation/chapter58/58-02.md)
- [58.3　线性基线、提升树与表格网络](part15-graph-recommendation/chapter58/58-03.md)
- [58.4　列嵌入、特征交互与注意力](part15-graph-recommendation/chapter58/58-04.md)
- [58.5　长尾分布、重采样与代价敏感损失](part15-graph-recommendation/chapter58/58-05.md)
- [58.6　精确率、召回率与人工审核预算](part15-graph-recommendation/chapter58/58-06.md)
- [58.7　跨群体、跨时间和跨数据集检验](part15-graph-recommendation/chapter58/58-07.md)
- [58.8　TabPFN、TabICL 与表格上下文学习](part15-graph-recommendation/chapter58/58-08.md)
- [58.A　习题](part15-graph-recommendation/chapter58/58-09.md)
- [58.B　习题解答](part15-graph-recommendation/chapter58/58-10.md)
- [58.C　本章参考文献](part15-graph-recommendation/chapter58/58-11.md)
- [58.D　专题文献](part15-graph-recommendation/chapter58/58-12.md)

### 第 59 章　时间序列预测、插补与异常检测

- [59.1　预测原点、预测区间与可见信息](part15-graph-recommendation/chapter59/59-01.md)
- [59.2　季节性、趋势与朴素基线](part15-graph-recommendation/chapter59/59-02.md)
- [59.3　递归预测、直接预测与多步输出](part15-graph-recommendation/chapter59/59-03.md)
- [59.4　从概率自回归到分位数预测](part15-graph-recommendation/chapter59/59-04.md)
- [59.5　多变量分块与时间序列表示](part15-graph-recommendation/chapter59/59-05.md)
- [59.6　不规则采样、缺测机制与插补](part15-graph-recommendation/chapter59/59-06.md)
- [59.7　异常评分、告警与检测延迟](part15-graph-recommendation/chapter59/59-07.md)
- [59.8　滚动验证与跨序列评测](part15-graph-recommendation/chapter59/59-08.md)
- [59.9　时间序列基础模型的零样本检验](part15-graph-recommendation/chapter59/59-09.md)
- [59.A　习题](part15-graph-recommendation/chapter59/59-10.md)
- [59.B　习题解答](part15-graph-recommendation/chapter59/59-11.md)
- [59.C　本章参考文献](part15-graph-recommendation/chapter59/59-12.md)
- [59.D　专题文献](part15-graph-recommendation/chapter59/59-13.md)

<a id="part-16"></a>

## 第 16 篇　连续动力学与生成机制
> 取一张只有四个像素的黑白图. 可以逐点给出条件概率，先猜一个隐变量，也可以从噪声出发逐渐把图变清楚. 这些办法生成了相似的图像，训练时看见的目标和采样时必须等待的步骤却很不同.

### 第 60 章　动力学：微分方程与生成流

- [60.A　符号约定](part16-dynamics-generation/chapter60/60-01.md)
- [60.1　常微分方程](part16-dynamics-generation/chapter60/60-02.md)
- [60.2　数值求解器](part16-dynamics-generation/chapter60/60-03.md)
- [60.3　神经常微分方程、伴随法与连续流](part16-dynamics-generation/chapter60/60-04.md)
- [60.4　随机微分方程](part16-dynamics-generation/chapter60/60-05.md)
- [60.5　Fokker--Planck方程与概率流](part16-dynamics-generation/chapter60/60-06.md)
- [60.6　得分匹配与扩散模型](part16-dynamics-generation/chapter60/60-07.md)
- [60.7　流匹配与最优输运](part16-dynamics-generation/chapter60/60-08.md)
- [60.8　补充阅读](part16-dynamics-generation/chapter60/60-09.md)

### 第 61 章　隐变量生成模型、可逆流与能量模型

- [61.1　自回归分解与潜变量边际化](part16-dynamics-generation/chapter61/61-01.md)
- [61.2　变分自编码器与摊销推断](part16-dynamics-generation/chapter61/61-02.md)
- [61.3　后验坍缩、码率与失真](part16-dynamics-generation/chapter61/61-03.md)
- [61.4　离散潜变量、码率与两阶段生成](part16-dynamics-generation/chapter61/61-04.md)
- [61.5　耦合层与逐层可逆变换](part16-dynamics-generation/chapter61/61-05.md)
- [61.6　逐层换元与连续时间流](part16-dynamics-generation/chapter61/61-06.md)
- [61.7　能量建模、负相与配分函数](part16-dynamics-generation/chapter61/61-07.md)
- [61.8　似然、样本质量与条件控制](part16-dynamics-generation/chapter61/61-08.md)
- [61.A　习题](part16-dynamics-generation/chapter61/61-09.md)
- [61.B　习题解答](part16-dynamics-generation/chapter61/61-10.md)
- [61.C　本章参考文献](part16-dynamics-generation/chapter61/61-11.md)
- [61.D　专题文献](part16-dynamics-generation/chapter61/61-12.md)

### 第 62 章　联想记忆、玻尔兹曼机与深度信念网络

- [62.1　从相似度检索到内容寻址](part16-dynamics-generation/chapter62/62-01.md)
- [62.2　Hopfield 网络的状态与能量](part16-dynamics-generation/chapter62/62-02.md)
- [62.3　吸引域、容量与伪记忆](part16-dynamics-generation/chapter62/62-03.md)
- [62.4　从确定性更新到玻尔兹曼分布](part16-dynamics-generation/chapter62/62-04.md)
- [62.5　受限玻尔兹曼机与对比散度](part16-dynamics-generation/chapter62/62-05.md)
- [62.6　逐层预训练与深度信念网络](part16-dynamics-generation/chapter62/62-06.md)
- [62.7　深层自编码器、主成分投影与 t-SNE](part16-dynamics-generation/chapter62/62-07.md)
- [62.8　现代 Hopfield 网络与注意力](part16-dynamics-generation/chapter62/62-08.md)
- [62.A　习题](part16-dynamics-generation/chapter62/62-09.md)
- [62.B　习题解答](part16-dynamics-generation/chapter62/62-10.md)
- [62.C　本章参考文献](part16-dynamics-generation/chapter62/62-11.md)
- [62.D　专题文献](part16-dynamics-generation/chapter62/62-12.md)

### 第 63 章　生成对抗网络

- [63.A　记号](part16-dynamics-generation/chapter63/63-01.md)
- [63.1　生成对抗网络](part16-dynamics-generation/chapter63/63-02.md)
- [63.2　对抗目标与散度](part16-dynamics-generation/chapter63/63-03.md)
- [63.3　相对式目标](part16-dynamics-generation/chapter63/63-04.md)
- [63.4　梯度惩罚与收敛性](part16-dynamics-generation/chapter63/63-05.md)
- [63.5　对抗式图像生成](part16-dynamics-generation/chapter63/63-06.md)
- [63A　生成图像的分布评价](part16-dynamics-generation/chapter63/63-07.md)
- [63A.1　有限阶矩与分布可辨识性](part16-dynamics-generation/chapter63/63-08.md)
- [63A.2　高斯分布之间的最优传输](part16-dynamics-generation/chapter63/63-09.md)
- [63A.3　有限样本偏差与模型比较](part16-dynamics-generation/chapter63/63-10.md)
- [63A.4　分布距离求导与小批量估计](part16-dynamics-generation/chapter63/63-11.md)
- [拓展阅读文献](part16-dynamics-generation/chapter63/63-12.md)
- [63.6　条件生成](part16-dynamics-generation/chapter63/63-13.md)
- [63.7　GAN 之外的对抗损失](part16-dynamics-generation/chapter63/63-14.md)
- [63.8　延伸阅读](part16-dynamics-generation/chapter63/63-15.md)
- [63.B　专题文献](part16-dynamics-generation/chapter63/63-16.md)

### 第 64 章　扩散模型

- [64.1　去噪与得分](part16-dynamics-generation/chapter64/64-01.md)
- [64.2　高斯路径：扩散与流匹配](part16-dynamics-generation/chapter64/64-02.md)
- [64.3　通过积分采样](part16-dynamics-generation/chapter64/64-03.md)
- [64.4　图像扩散](part16-dynamics-generation/chapter64/64-04.md)
- [64.5　采样器、反演与编辑](part16-dynamics-generation/chapter64/64-05.md)
- [64.6　似然、加权与设计空间](part16-dynamics-generation/chapter64/64-06.md)
- [64.7　潜在扩散与Transformer](part16-dynamics-generation/chapter64/64-07.md)
- [64.8　少步生成](part16-dynamics-generation/chapter64/64-08.md)
- [64A　连续扩散、概率流与流匹配](part16-dynamics-generation/chapter64/64-09.md)
- [64A.1　高斯前向过程与终端分布](part16-dynamics-generation/chapter64/64-10.md)
- [64A.2　后验均值与得分函数](part16-dynamics-generation/chapter64/64-11.md)
- [64A.3　反向条件分布与随机采样](part16-dynamics-generation/chapter64/64-12.md)
- [64A.4　反向随机过程与概率流](part16-dynamics-generation/chapter64/64-13.md)
- [64A.5　条件速度场的边缘化](part16-dynamics-generation/chapter64/64-14.md)
- [64A.6　噪声、样本与速度参数化](part16-dynamics-generation/chapter64/64-15.md)
- [64A.7　条件引导与密度演化](part16-dynamics-generation/chapter64/64-16.md)
- [64A.8　数值求解器与函数求值预算](part16-dynamics-generation/chapter64/64-17.md)
- [64A.9　一致性映射与少步生成](part16-dynamics-generation/chapter64/64-18.md)
- [拓展阅读文献](part16-dynamics-generation/chapter64/64-19.md)
- [64.9　离散扩散](part16-dynamics-generation/chapter64/64-20.md)
- [64B　离散生成模型与条件采样](part16-dynamics-generation/chapter64/64-21.md)
- [64B.1　联合分布的链式分解](part16-dynamics-generation/chapter64/64-22.md)
- [64B.2　指数竞赛与类别采样](part16-dynamics-generation/chapter64/64-23.md)
- [64B.3　终点约束与条件路径](part16-dynamics-generation/chapter64/64-24.md)
- [64B.4　截断采样和序列概率](part16-dynamics-generation/chapter64/64-25.md)
- [64B.5　并行填充的条件独立假设](part16-dynamics-generation/chapter64/64-26.md)
- [64B.6　吸收态扩散与反向转移](part16-dynamics-generation/chapter64/64-27.md)
- [64B.7　连续时间马尔可夫跳跃过程](part16-dynamics-generation/chapter64/64-28.md)
- [64B.8　推测解码与分布校正](part16-dynamics-generation/chapter64/64-29.md)
- [64B.9　并行粒度和实际计算代价](part16-dynamics-generation/chapter64/64-30.md)
- [拓展阅读文献](part16-dynamics-generation/chapter64/64-31.md)
- [64.10　延伸阅读](part16-dynamics-generation/chapter64/64-32.md)
- [64.A　专题文献](part16-dynamics-generation/chapter64/64-33.md)

### 第 65 章　图像与声音的自回归生成

- [65.1　从语言模型到二维联合分布](part16-dynamics-generation/chapter65/65-01.md)
- [65.2　PixelRNN 与 PixelCNN 的因果感受野](part16-dynamics-generation/chapter65/65-02.md)
- [65.3　有条件生成与图像补全](part16-dynamics-generation/chapter65/65-03.md)
- [65.4　WaveNet 的膨胀卷积与波形建模](part16-dynamics-generation/chapter65/65-04.md)
- [65.5　离散潜变量与分层先验](part16-dynamics-generation/chapter65/65-05.md)
- [65.6　VQGAN 与视觉词元序列](part16-dynamics-generation/chapter65/65-06.md)
- [65.7　从逐词元到逐尺度的 VAR](part16-dynamics-generation/chapter65/65-07.md)
- [65.8　压缩率、似然与感知质量](part16-dynamics-generation/chapter65/65-08.md)
- [65.A　习题](part16-dynamics-generation/chapter65/65-09.md)
- [65.B　习题解答](part16-dynamics-generation/chapter65/65-10.md)
- [65.C　本章参考文献](part16-dynamics-generation/chapter65/65-11.md)
- [65.D　专题文献](part16-dynamics-generation/chapter65/65-12.md)

### 第 66 章　自回归扩散与分块生成

- [66.1　从 AR-Diffusion 看两种时间顺序](part16-dynamics-generation/chapter66/66-01.md)
- [66.2　随机顺序自回归与掩蔽扩散](part16-dynamics-generation/chapter66/66-02.md)
- [66.3　跨块自回归、块内去噪](part16-dynamics-generation/chapter66/66-03.md)
- [66.4　跨块并行与扩散草稿](part16-dynamics-generation/chapter66/66-04.md)
- [66.5　MAR 的连续视觉词元](part16-dynamics-generation/chapter66/66-05.md)
- [66.6　VAR、MAR 与 D-AR 的区别](part16-dynamics-generation/chapter66/66-06.md)
- [66.7　DiffAR、滚动扩散与 Diffusion Forcing](part16-dynamics-generation/chapter66/66-07.md)
- [66.8　因果视频生成与历史误差](part16-dynamics-generation/chapter66/66-08.md)
- [66.9　从生成困惑度到解码偏差](part16-dynamics-generation/chapter66/66-09.md)
- [66.10　同等质量下怎样比较速度](part16-dynamics-generation/chapter66/66-10.md)
- [66.A　习题](part16-dynamics-generation/chapter66/66-11.md)
- [66.B　习题解答](part16-dynamics-generation/chapter66/66-12.md)
- [66.C　本章参考文献](part16-dynamics-generation/chapter66/66-13.md)
- [66.D　专题文献](part16-dynamics-generation/chapter66/66-14.md)

<a id="part-17"></a>

## 第 17 篇　视觉、语音与多模态学习
> 一段车站录像里，有人向画面外指了指，说``那一班已经开了''. 理解这句话要定位手势、恢复视角、对齐口型和声音，还要知道事件发生的顺序. 我们先各自处理这些信号，再问一个联合模型是否真的用了它们.

### 第 67 章　现代目标检测与可提示分割

- [67.1　从 YOLO、SSD 到集合预测](part17-multimodal/chapter67/67-01.md)
- [67.2　DETR 的对象查询与二分匹配](part17-multimodal/chapter67/67-02.md)
- [67.3　多尺度特征、视觉主干与可变形注意力](part17-multimodal/chapter67/67-03.md)
- [67.4　实例分割、全景分割与 Mask2Former](part17-multimodal/chapter67/67-04.md)
- [67.5　用文本指定目标](part17-multimodal/chapter67/67-05.md)
- [67.6　从 SAM 到 SAM 3 的提示与概念](part17-multimodal/chapter67/67-06.md)
- [67.7　提示预算与跨域分割评测](part17-multimodal/chapter67/67-07.md)
- [67.A　习题](part17-multimodal/chapter67/67-08.md)
- [67.B　习题解答](part17-multimodal/chapter67/67-09.md)
- [67.C　本章参考文献](part17-multimodal/chapter67/67-10.md)
- [67.D　专题文献](part17-multimodal/chapter67/67-11.md)

### 第 68 章　三维视觉与神经渲染

- [68.1　相机模型与坐标变换](part17-multimodal/chapter68/68-01.md)
- [68.2　多视图匹配与几何参照](part17-multimodal/chapter68/68-02.md)
- [68.3　点云、体素、网格与隐式场](part17-multimodal/chapter68/68-03.md)
- [68.4　沿射线的体渲染](part17-multimodal/chapter68/68-04.md)
- [68.5　神经辐射场与新视角合成](part17-multimodal/chapter68/68-05.md)
- [68.6　三维高斯泼溅](part17-multimodal/chapter68/68-06.md)
- [68.7　动态场景与几何评估](part17-multimodal/chapter68/68-07.md)
- [68.8　DUSt3R、VGGT 与前馈三维恢复](part17-multimodal/chapter68/68-08.md)
- [68.A　习题](part17-multimodal/chapter68/68-09.md)
- [68.B　习题解答](part17-multimodal/chapter68/68-10.md)
- [68.C　本章参考文献](part17-multimodal/chapter68/68-11.md)
- [68.D　专题文献](part17-multimodal/chapter68/68-12.md)

### 第 69 章　视频理解与视频生成

- [69.1　帧率、片段与动作边界](part17-multimodal/chapter69/69-01.md)
- [69.2　三维卷积与时空注意力](part17-multimodal/chapter69/69-02.md)
- [69.3　遮蔽视频建模与特征预测](part17-multimodal/chapter69/69-03.md)
- [69.4　动作定位、跟踪与遮挡](part17-multimodal/chapter69/69-04.md)
- [69.5　长视频检索与时序证据](part17-multimodal/chapter69/69-05.md)
- [69.6　视频生成的压缩与可见历史](part17-multimodal/chapter69/69-06.md)
- [69.7　动作遵循、物理常识与长期一致性](part17-multimodal/chapter69/69-07.md)
- [69.A　习题](part17-multimodal/chapter69/69-08.md)
- [69.B　习题解答](part17-multimodal/chapter69/69-09.md)
- [69.C　本章参考文献](part17-multimodal/chapter69/69-10.md)
- [69.D　专题文献](part17-multimodal/chapter69/69-11.md)

### 第 70 章　语音识别、音频表示与合成

- [70.1　波形、分帧与听觉频谱](part17-multimodal/chapter70/70-01.md)
- [70.2　从音频帧到词元序列](part17-multimodal/chapter70/70-02.md)
- [70.3　连接时序分类与路径求和](part17-multimodal/chapter70/70-03.md)
- [70.4　从编码器与解码器到流式识别](part17-multimodal/chapter70/70-04.md)
- [70.5　自监督语音、弱监督与静音误转写](part17-multimodal/chapter70/70-05.md)
- [70.6　从 Tacotron 2 到 FastSpeech 与音频词元](part17-multimodal/chapter70/70-06.md)
- [70.7　错误率、口音差异与实时延迟](part17-multimodal/chapter70/70-07.md)
- [70.8　汉语方言、口音与字错率](part17-multimodal/chapter70/70-08.md)
- [70.A　习题](part17-multimodal/chapter70/70-09.md)
- [70.B　习题解答](part17-multimodal/chapter70/70-10.md)
- [70.C　本章参考文献](part17-multimodal/chapter70/70-11.md)
- [70.D　专题文献](part17-multimodal/chapter70/70-12.md)

### 第 71 章　视觉语言模型与跨模态对齐

- [71.1　图文数据的正例、负例和偏差](part17-multimodal/chapter71/71-01.md)
- [71.2　CLIP、SigLIP 2 与图文对齐](part17-multimodal/chapter71/71-02.md)
- [71.3　相似度、组合关系与区域指代](part17-multimodal/chapter71/71-03.md)
- [71.4　视觉编码器、连接器与语言模型](part17-multimodal/chapter71/71-04.md)
- [71.5　视觉指令微调](part17-multimodal/chapter71/71-05.md)
- [71.6　分辨率、图块和上下文预算](part17-multimodal/chapter71/71-06.md)
- [71.7　从 MMMU 到排除文字捷径的评测](part17-multimodal/chapter71/71-07.md)
- [71.A　习题](part17-multimodal/chapter71/71-08.md)
- [71.B　习题解答](part17-multimodal/chapter71/71-09.md)
- [71.C　本章参考文献](part17-multimodal/chapter71/71-10.md)
- [71.D　专题文献](part17-multimodal/chapter71/71-11.md)

### 第 72 章　多模态融合、生成与交互

- [72.1　多模态对应、互补与冲突](part17-multimodal/chapter72/72-01.md)
- [72.2　异步流与跨模态时间对齐](part17-multimodal/chapter72/72-02.md)
- [72.3　早期融合、后期融合与交叉注意力](part17-multimodal/chapter72/72-03.md)
- [72.4　缺失模态与跨模态迁移](part17-multimodal/chapter72/72-04.md)
- [72.5　交错序列与多模态生成](part17-multimodal/chapter72/72-05.md)
- [72.6　流式语音与双工交互](part17-multimodal/chapter72/72-06.md)
- [72.7　怎样验证模型采用了哪条证据](part17-multimodal/chapter72/72-07.md)
- [72.A　习题](part17-multimodal/chapter72/72-08.md)
- [72.B　习题解答](part17-multimodal/chapter72/72-09.md)
- [72.C　本章参考文献](part17-multimodal/chapter72/72-10.md)
- [72.D　专题文献](part17-multimodal/chapter72/72-11.md)

<a id="part-18"></a>

## 第 18 篇　解释、干预与模型失效
> 遮住照片上的一小块，分类分数就变了. 这块区域究竟是模型使用的线索、现实事件的原因，还是一次不自然的输入改动？把问题分成三步，先解释预测，再说明怎样识别干预效应，最后界定模型能承受的变化.

### 第 73 章　可解释性、特征归因与机制分析

- [73.1　局部解释、全局规律与透明模型](part18-interpretability-failure/chapter73/73-01.md)
- [73.2　局部代理、SHAP 与参照分布](part18-interpretability-failure/chapter73/73-02.md)
- [73.3　梯度、积分梯度与参考输入](part18-interpretability-failure/chapter73/73-03.md)
- [73.4　卷积特征与类激活图](part18-interpretability-failure/chapter73/73-04.md)
- [73.5　探测、稀疏特征与机制定位](part18-interpretability-failure/chapter73/73-05.md)
- [73.6　从语言模型干预到跨模态解释](part18-interpretability-failure/chapter73/73-06.md)
- [73.7　忠实性、分布变化与条件补全](part18-interpretability-failure/chapter73/73-07.md)
- [73.A　习题](part18-interpretability-failure/chapter73/73-08.md)
- [73.B　习题解答](part18-interpretability-failure/chapter73/73-09.md)
- [73.C　本章参考文献](part18-interpretability-failure/chapter73/73-10.md)
- [73.D　专题文献](part18-interpretability-failure/chapter73/73-11.md)

### 第 74 章　因果推断与因果表示学习

- [74.1　观察、干预与反事实](part18-interpretability-failure/chapter74/74-01.md)
- [74.2　结构方程与数据生成图](part18-interpretability-failure/chapter74/74-02.md)
- [74.3　混杂、碰撞点与调整集](part18-interpretability-failure/chapter74/74-03.md)
- [74.4　因果效应的识别条件](part18-interpretability-failure/chapter74/74-04.md)
- [74.5　用神经网络估计异质效应](part18-interpretability-failure/chapter74/74-05.md)
- [74.6　因果抽象与表示可辨识性](part18-interpretability-failure/chapter74/74-06.md)
- [74.7　预测世界模型的因果边界](part18-interpretability-failure/chapter74/74-07.md)
- [74.A　习题](part18-interpretability-failure/chapter74/74-08.md)
- [74.B　习题解答](part18-interpretability-failure/chapter74/74-09.md)
- [74.C　本章参考文献](part18-interpretability-failure/chapter74/74-10.md)
- [74.D　专题文献](part18-interpretability-failure/chapter74/74-11.md)

### 第 75 章　对抗鲁棒性与模型失效分析

- [75.1　自然偏移、分布外输入与最坏情形](part18-interpretability-failure/chapter75/75-01.md)
- [75.2　威胁模型和评估范围](part18-interpretability-failure/chapter75/75-02.md)
- [75.3　分类间隔与局部灵敏度](part18-interpretability-failure/chapter75/75-03.md)
- [75.4　最差群体、经验风险与最坏情形](part18-interpretability-failure/chapter75/75-04.md)
- [75.5　稳健训练与数据增强](part18-interpretability-failure/chapter75/75-05.md)
- [75.6　随机平滑、适用半径与拒识](part18-interpretability-failure/chapter75/75-06.md)
- [75.7　跨模态误差与报告规范](part18-interpretability-failure/chapter75/75-07.md)
- [75.A　习题](part18-interpretability-failure/chapter75/75-08.md)
- [75.B　习题解答](part18-interpretability-failure/chapter75/75-09.md)
- [75.C　本章参考文献](part18-interpretability-failure/chapter75/75-10.md)
- [75.D　专题文献](part18-interpretability-failure/chapter75/75-11.md)

<a id="part-19"></a>

## 第 19 篇　世界模型、博弈与具身智能
> 桌上的小球滚过挡板，消失了两秒. 预测下一幅画面时可以等它重现，伸手去接时却必须提前决定往哪里动. 一个能生成逼真画面的系统还缺什么才能帮助行动？把这个问题带到模拟器、机械臂和看不见对手手牌的博弈中.

### 第 76 章　世界模型（一）从观测学习潜在动力学

- [76.1　预测对象与使用目的](part19-world-models-embodied/chapter76/76-01.md)
- [76.2　部分可观测环境与历史信息](part19-world-models-embodied/chapter76/76-02.md)
- [76.3　观测编码、潜在状态与动作条件转移](part19-world-models-embodied/chapter76/76-03.md)
- [76.4　确定性记忆与随机潜变量](part19-world-models-embodied/chapter76/76-04.md)
- [76.5　先验预测与后验校正](part19-world-models-embodied/chapter76/76-05.md)
- [76.6　重建、奖励与无解码器目标](part19-world-models-embodied/chapter76/76-06.md)
- [76.7　联合嵌入预测与动作条件](part19-world-models-embodied/chapter76/76-07.md)
- [76.8　单步误差、长时展开与可迁移性](part19-world-models-embodied/chapter76/76-08.md)
- [76.A　习题](part19-world-models-embodied/chapter76/76-09.md)
- [76.B　习题解答](part19-world-models-embodied/chapter76/76-10.md)
- [76.C　本章参考文献](part19-world-models-embodied/chapter76/76-11.md)
- [76.D　专题文献](part19-world-models-embodied/chapter76/76-12.md)

### 第 77 章　世界模型（二）想象、搜索与长程决策

- [77.1　何时需要一个模型](part19-world-models-embodied/chapter77/77-01.md)
- [77.2　在潜在空间中滚动规划](part19-world-models-embodied/chapter77/77-02.md)
- [77.3　Dreamer 的想象轨迹](part19-world-models-embodied/chapter77/77-03.md)
- [77.4　行动者、价值函数与多步回报](part19-world-models-embodied/chapter77/77-04.md)
- [77.5　MuZero 与决策相关的预测](part19-world-models-embodied/chapter77/77-05.md)
- [77.6　LS-Imagine 与长短期跳转](part19-world-models-embodied/chapter77/77-06.md)
- [77.7　分层规划与可扩展的想象训练](part19-world-models-embodied/chapter77/77-07.md)
- [77.8　模型误差与真实环境对照](part19-world-models-embodied/chapter77/77-08.md)
- [77.A　习题](part19-world-models-embodied/chapter77/77-09.md)
- [77.B　习题解答](part19-world-models-embodied/chapter77/77-10.md)
- [77.C　本章参考文献](part19-world-models-embodied/chapter77/77-11.md)
- [77.D　专题文献](part19-world-models-embodied/chapter77/77-12.md)

### 第 78 章　世界模型（三）可交互视频与模拟环境

- [78.1　被动视频、可控生成与交互环境](part19-world-models-embodied/chapter78/78-01.md)
- [78.2　潜在动作和可执行动作](part19-world-models-embodied/chapter78/78-02.md)
- [78.3　从视频表示到目标图像规划](part19-world-models-embodied/chapter78/78-03.md)
- [78.4　时空生成、回访与长时记忆](part19-world-models-embodied/chapter78/78-04.md)
- [78.5　几何、遮挡、接触和物体恒常性](part19-world-models-embodied/chapter78/78-05.md)
- [78.6　可交互世界的动作对照](part19-world-models-embodied/chapter78/78-06.md)
- [78.7　画面、动作与任务是否一致](part19-world-models-embodied/chapter78/78-07.md)
- [78.8　模拟结果能否预测实机表现](part19-world-models-embodied/chapter78/78-08.md)
- [78.A　习题](part19-world-models-embodied/chapter78/78-09.md)
- [78.B　习题解答](part19-world-models-embodied/chapter78/78-10.md)
- [78.C　本章参考文献](part19-world-models-embodied/chapter78/78-11.md)
- [78.D　专题文献](part19-world-models-embodied/chapter78/78-12.md)

### 第 79 章　具身智能与视觉语言动作模型

- [79.1　感知、指令、动作和反馈](part19-world-models-embodied/chapter79/79-01.md)
- [79.2　示范、行为克隆与闭环偏移](part19-world-models-embodied/chapter79/79-02.md)
- [79.3　动作分块与控制频率](part19-world-models-embodied/chapter79/79-03.md)
- [79.4　扩散策略与流匹配策略](part19-world-models-embodied/chapter79/79-04.md)
- [79.5　视觉语言动作模型的分层输出](part19-world-models-embodied/chapter79/79-05.md)
- [79.6　直接策略、世界模型与混合控制](part19-world-models-embodied/chapter79/79-06.md)
- [79.7　换指令、换目标与换实体](part19-world-models-embodied/chapter79/79-07.md)
- [79.8　实机评估、失败恢复与接管](part19-world-models-embodied/chapter79/79-08.md)
- [79.A　习题](part19-world-models-embodied/chapter79/79-09.md)
- [79.B　习题解答](part19-world-models-embodied/chapter79/79-10.md)
- [79.C　本章参考文献](part19-world-models-embodied/chapter79/79-11.md)
- [79.D　专题文献](part19-world-models-embodied/chapter79/79-12.md)

### 第 80 章　从 AlphaGo 到隐藏信息博弈

- [80.1　从 TD-Gammon 到博弈树](part19-world-models-embodied/chapter80/80-01.md)
- [80.2　AlphaGo 的策略、价值与搜索](part19-world-models-embodied/chapter80/80-02.md)
- [80.3　AlphaGo Zero 与 AlphaZero](part19-world-models-embodied/chapter80/80-03.md)
- [80.4　MuZero 为什么可以不重建棋盘](part19-world-models-embodied/chapter80/80-04.md)
- [80.5　观测受限与策略群体](part19-world-models-embodied/chapter80/80-05.md)
- [80.6　信息集与反事实遗憾](part19-world-models-embodied/chapter80/80-06.md)
- [80.7　双人与多人扑克的策略评估](part19-world-models-embodied/chapter80/80-07.md)
- [80.8　平均棋力与跨对手表现](part19-world-models-embodied/chapter80/80-08.md)
- [80.A　习题](part19-world-models-embodied/chapter80/80-09.md)
- [80.B　习题解答](part19-world-models-embodied/chapter80/80-10.md)
- [80.C　本章参考文献](part19-world-models-embodied/chapter80/80-11.md)
- [80.D　专题文献](part19-world-models-embodied/chapter80/80-12.md)

<a id="part-20"></a>

## 第 20 篇　科学计算与结构预测
> 一张图可能表示温度场、电子密度，也可能是仪器得到的投影. 先分清网络是在推进已知状态、估计未知结构，还是从测量恢复原信号. 每换一次任务，都要重新判断哪些规律由物理给定，哪些性质必须拿独立数据来验证.

### 第 81 章　科学机器学习与神经算子

- [81.1　状态、场、参数与观测算子](part20-science/chapter81/81-01.md)
- [81.2　数据拟合与物理约束](part20-science/chapter81/81-02.md)
- [81.3　物理信息神经网络](part20-science/chapter81/81-03.md)
- [81.4　尺度、数值精度与优化停滞](part20-science/chapter81/81-04.md)
- [81.5　学习从函数到函数的映射](part20-science/chapter81/81-05.md)
- [81.6　傅里叶神经算子](part20-science/chapter81/81-06.md)
- [81.7　守恒、稳定性与长期误差](part20-science/chapter81/81-07.md)
- [81.8　偏微分方程基础模型与跨方程检验](part20-science/chapter81/81-08.md)
- [81.A　习题](part20-science/chapter81/81-09.md)
- [81.B　习题解答](part20-science/chapter81/81-10.md)
- [81.C　本章参考文献](part20-science/chapter81/81-11.md)
- [81.D　专题文献](part20-science/chapter81/81-12.md)

### 第 82 章　分子与材料的几何表示学习

- [82.1　坐标、邻域与周期边界](part20-science/chapter82/82-01.md)
- [82.2　旋转、置换与广延性](part20-science/chapter82/82-02.md)
- [82.3　从 Deep Potential、SchNet 到 MACE](part20-science/chapter82/82-03.md)
- [82.4　Equiformer 与等变图注意力](part20-science/chapter82/82-04.md)
- [82.5　从势能到力和曲率](part20-science/chapter82/82-05.md)
- [82.6　相邻帧、组成与结构家族的留出](part20-science/chapter82/82-06.md)
- [82.7　单帧误差、轨迹稳定与统计量](part20-science/chapter82/82-07.md)
- [82.8　CHGNet、MACE-MP-0 与预训练势](part20-science/chapter82/82-08.md)
- [82.9　GNoME、Matbench Discovery 与稳定性筛选](part20-science/chapter82/82-09.md)
- [82.10　怎样界定一种材料的新颖性](part20-science/chapter82/82-10.md)
- [82.A　习题](part20-science/chapter82/82-11.md)
- [82.B　习题解答](part20-science/chapter82/82-12.md)
- [82.C　本章参考文献](part20-science/chapter82/82-13.md)
- [82.D　专题文献](part20-science/chapter82/82-14.md)

### 第 83 章　AlphaFold 与蛋白质结构预测

- [83.1　从序列到三维结构假设](part20-science/chapter83/83-01.md)
- [83.2　第一代 AlphaFold 的距离分布](part20-science/chapter83/83-02.md)
- [83.3　AlphaFold 2 的 Evoformer](part20-science/chapter83/83-03.md)
- [83.4　局部坐标与不变点注意力](part20-science/chapter83/83-04.md)
- [83.5　RoseTTAFold 与 ESMFold](part20-science/chapter83/83-05.md)
- [83.6　AlphaFold 3 的 Pairformer 与坐标扩散](part20-science/chapter83/83-06.md)
- [83.7　从 pLDDT、PAE 到界面置信度](part20-science/chapter83/83-07.md)
- [83.8　CASP 盲评、FoldBench 与界面评估](part20-science/chapter83/83-08.md)
- [83.9　高置信预测与独立观测](part20-science/chapter83/83-09.md)
- [83.10　从静态结构到构象系综](part20-science/chapter83/83-10.md)
- [83.A　习题](part20-science/chapter83/83-11.md)
- [83.B　习题解答](part20-science/chapter83/83-12.md)
- [83.C　本章参考文献](part20-science/chapter83/83-13.md)
- [83.D　专题文献](part20-science/chapter83/83-14.md)

### 第 84 章　全球天气预报与地球系统建模

- [84.1　观测、资料同化与预报起点](part20-science/chapter84/84-01.md)
- [84.2　球面网格与多步预报](part20-science/chapter84/84-02.md)
- [84.3　GraphCast 的多尺度图](part20-science/chapter84/84-03.md)
- [84.4　GenCast 的自回归扩散](part20-science/chapter84/84-04.md)
- [84.5　集合预报与概率评分](part20-science/chapter84/84-05.md)
- [84.6　全球平均值与局地极端](part20-science/chapter84/84-06.md)
- [84.7　动能谱与物理一致性](part20-science/chapter84/84-07.md)
- [84.8　雷达降水临近预报](part20-science/chapter84/84-08.md)
- [84.9　从天气到气候与地球系统](part20-science/chapter84/84-09.md)
- [84.A　习题](part20-science/chapter84/84-10.md)
- [84.B　习题解答](part20-science/chapter84/84-11.md)
- [84.C　本章参考文献](part20-science/chapter84/84-12.md)
- [84.D　专题文献](part20-science/chapter84/84-13.md)

### 第 85 章　成像逆问题与学习重建

- [85.1　观测算子、噪声与不可辨识性](part20-science/chapter85/85-01.md)
- [85.2　零空间、正则化与压缩感知](part20-science/chapter85/85-02.md)
- [85.3　U-Net、跳跃连接与重建先验](part20-science/chapter85/85-03.md)
- [85.4　从 ISTA、LISTA 到数据一致性](part20-science/chapter85/85-04.md)
- [85.5　扩散先验与后验采样](part20-science/chapter85/85-05.md)
- [85.6　从 fastMRI 看公平对照](part20-science/chapter85/85-06.md)
- [85.7　不存在的细节与遗漏的结构](part20-science/chapter85/85-07.md)
- [85.8　跨算子与跨数据集复核](part20-science/chapter85/85-08.md)
- [85.A　习题](part20-science/chapter85/85-09.md)
- [85.B　习题解答](part20-science/chapter85/85-10.md)
- [85.C　本章参考文献](part20-science/chapter85/85-11.md)
- [85.D　专题文献](part20-science/chapter85/85-12.md)

<a id="part-21"></a>

## 第 21 篇　隐私、公平与上线维护
> 系统上线以后，训练样本的来源会随模型的决定而变. 如果只有被选中的人留下反馈，下一轮模型会进一步相信什么？最后从一个人的资料怎样进入一次更新出发，追到整个系统什么时候应当停止更新.

### 第 86 章　隐私、联邦学习与群体公平

- [86.1　个人、样本与邻接数据集](part21-privacy-fairness/chapter86/86-01.md)
- [86.2　差分隐私与组合](part21-privacy-fairness/chapter86/86-02.md)
- [86.3　逐样本裁剪与加噪训练](part21-privacy-fairness/chapter86/86-03.md)
- [86.4　联邦平均与局部更新](part21-privacy-fairness/chapter86/86-04.md)
- [86.5　非同分布数据和个性化](part21-privacy-fairness/chapter86/86-05.md)
- [86.6　群体误差与样本选择](part21-privacy-fairness/chapter86/86-06.md)
- [86.7　从概率到分档与实际决策](part21-privacy-fairness/chapter86/86-07.md)
- [86.A　习题](part21-privacy-fairness/chapter86/86-08.md)
- [86.B　习题解答](part21-privacy-fairness/chapter86/86-09.md)
- [86.C　本章参考文献](part21-privacy-fairness/chapter86/86-10.md)
- [86.D　专题文献](part21-privacy-fairness/chapter86/86-11.md)

### 第 87 章　从数据质量到上线后的模型维护

- [87.1　数据契约与版本追踪](part21-privacy-fairness/chapter87/87-01.md)
- [87.2　标签噪声与人工复核](part21-privacy-fairness/chapter87/87-02.md)
- [87.3　切片评测与训练服务一致性](part21-privacy-fairness/chapter87/87-03.md)
- [87.4　延迟反馈与漂移告警](part21-privacy-fairness/chapter87/87-04.md)
- [87.5　线上对照、灰度与回退](part21-privacy-fairness/chapter87/87-05.md)
- [87.6　选择性标签与预测反馈](part21-privacy-fairness/chapter87/87-06.md)
- [87.7　再训练、回滚与模型版本](part21-privacy-fairness/chapter87/87-07.md)
- [87.A　习题](part21-privacy-fairness/chapter87/87-08.md)
- [87.B　习题解答](part21-privacy-fairness/chapter87/87-09.md)
- [87.C　本章参考文献](part21-privacy-fairness/chapter87/87-10.md)
- [87.D　专题文献](part21-privacy-fairness/chapter87/87-11.md)
