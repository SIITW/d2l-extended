# 模型架构图索引

从全书 1,459 幅 TikZ 矢量图中按主题筛选出 **280 幅核心架构、网络结构与计算流程图**，覆盖 **77 章**，按篇归类整理。点击所在节可直达正文语境，点击「SVG」可新窗口查看高清矢量原图。

## 第 1 篇　从数据到神经网络

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 3 | 同一观测模型下的单条损失与平均损失 | [03-08](part01-foundations/chapter03/03-08.md#fig-d3a-coarse) | [SVG](../assets/tikz/ch03/9abbc3a82069.svg) |
| 4 | 两个最小宽度网络的判别区域 | [04-01](part01-foundations/chapter04/04-01.md#fig-d4-xor) | [SVG](../assets/tikz/ch04/5f85728cb546.svg) |
| 4 | 在相邻窗口复用同一个差分网络 | [04-03](part01-foundations/chapter04/04-03.md#fig-d4-windows) | [SVG](../assets/tikz/ch04/5018e2058a3b.svg) |
| 4 | 两层各宽四 | [04-07](part01-foundations/chapter04/04-07.md#bx-4A-tree) | [SVG](../assets/tikz/ch04/4e914ac3d6b7.svg) |
| 4 | 共享线性残差块的短期放大 | [04-08](part01-foundations/chapter04/04-08.md#fig-d4a-shear) | [SVG](../assets/tikz/ch04/1e3985bc7c91.svg) |
| 4 | 一块前置归一化与一块后置归一化 | [04-10](part01-foundations/chapter04/04-10.md#bx-4A-prepost) | [SVG](../assets/tikz/ch04/3470eb5cecdb.svg) |
| 5 | 形状相同的四个残差块有两种参数组织方式 | [05-01](part01-foundations/chapter05/05-01.md#fig-d5-res) | [SVG](../assets/tikz/ch05/21b0b838a54e.svg) |
| 5 | 共享残差块内第一个仿射层的权重 | [05-02](part01-foundations/chapter05/05-02.md#fig-d5-names) | [SVG](../assets/tikz/ch05/566a939ecc5c.svg) |
| 5 | 六层链上五种分界的存储开销 | [05-08](part01-foundations/chapter05/05-08.md#fig-d5-memory) | [SVG](../assets/tikz/ch05/dc6c4f719d1c.svg) |

## 第 2 篇　从像素到物体

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 6 | 用卷积头保留空间维 | [06-07](part02-vision/chapter06/06-07.md#fig-d6-head) | [SVG](../assets/tikz/ch06/5a10a7c507e5.svg) |
| 7 | 早期 AlexNet 的通道分配 | [07-01](part02-vision/chapter07/07-01.md#fig-d7-partition) | [SVG](../assets/tikz/ch07/22bb54acd7a6.svg) |
| 7 | 同一加法在三个块中的作用 | [07-04](part02-vision/chapter07/07-04.md#fig-d7-rank) | [SVG](../assets/tikz/ch07/118ff0203e86.svg) |
| 7 | 将倒残差块与挤压激励结合的教学设计 | [07-05](part02-vision/chapter07/07-05.md#fig-d7-gain) | [SVG](../assets/tikz/ch07/dd047f6230d8.svg) |
| 8 | 两层跳跃连接的分割网络 | [08-11](part02-vision/chapter08/08-11.md#fig-d32-unet) | [SVG](../assets/tikz/ch08/92273e07033d.svg) |

## 第 3 篇　序列、注意力与状态

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 9 | 高峰状态的生成模型与滤波过程 | [09-01](part03-sequences-attention/chapter09/09-01.md#fig-d8-hmm) | [SVG](../assets/tikz/ch09/395cd6af4b1d.svg) |
| 9 | 一条长九字节的记录，预先给定块长为三、四、二 | [09-13](part03-sequences-attention/chapter09/09-13.md#bx-8A-patch) | [SVG](../assets/tikz/ch09/5d796a8724b9.svg) |
| 9 | 块级潜变量与字节级预测头 | [09-13](part03-sequences-attention/chapter09/09-13.md#fig-d8a-blt) | [SVG](../assets/tikz/ch09/b2244994a89a.svg) |
| 9 | 概率模型给出的单状态循环网络 | [09-15](part03-sequences-attention/chapter09/09-15.md#fig-d8-odds) | [SVG](../assets/tikz/ch09/e66fcbad167a.svg) |
| 10 | 带旋转位置编码的因果注意力头 | [10-05](part03-sequences-attention/chapter10/10-05.md#fig-d10a-head) | [SVG](../assets/tikz/ch10/e0e5a2bc372b.svg) |
| 10 | 四拍相对注意力的下标重排 | [10-06](part03-sequences-attention/chapter10/10-06.md#fig-d10a-skew) | [SVG](../assets/tikz/ch10/d8cdd95ece8c.svg) |
| 10 | 三段序列与两层分段递归 | [10-12](part03-sequences-attention/chapter10/10-12.md#fig-d10a-xl) | [SVG](../assets/tikz/ch10/d7994648edc6.svg) |
| 10 | 图块数增加一倍时以同一位移为参照调整频率 | [10-13](part03-sequences-attention/chapter10/10-13.md#fig-d10a-units) | [SVG](../assets/tikz/ch10/063565448d89.svg) |
| 10 | 反向传播的逻辑分块 | [10-16](part03-sequences-attention/chapter10/10-16.md#fig-d10-bwd) | [SVG](../assets/tikz/ch10/ad481a991c44.svg) |
| 10 | 两层归纳回路的理想化数据流 | [10-18](part03-sequences-attention/chapter10/10-18.md#fig-d10-succ) | [SVG](../assets/tikz/ch10/ccab578ecb07.svg) |
| 10 | 三种调节注意力输出的机制 | [10-19](part03-sequences-attention/chapter10/10-19.md#fig-d10-null) | [SVG](../assets/tikz/ch10/e7a97d23fbd6.svg) |
| 11 | 将四次块调用摊开 | [11-01](part03-sequences-attention/chapter11/11-01.md#fig-loop-unroll) | [SVG](../assets/tikz/ch11/99a8d2ff07d6.svg) |
| 11 | 合并以后重算注意力 | [11-05](part03-sequences-attention/chapter11/11-05.md#fig-d11-merge) | [SVG](../assets/tikz/ch11/fd356e5c52be.svg) |
| 11 | 按图块选择活跃行 | [11-05](part03-sequences-attention/chapter11/11-05.md#fig-d11-patches) | [SVG](../assets/tikz/ch11/97486e8e7b87.svg) |
| 11 | 一个稠密解码器的计算量分解 | [11-07](part03-sequences-attention/chapter11/11-07.md#fig-d11a-shape) | [SVG](../assets/tikz/ch11/c06d3abbbe38.svg) |
| 11 | 改变成本模型前后的可行边界 | [11-09](part03-sequences-attention/chapter11/11-09.md#fig-d11a-price) | [SVG](../assets/tikz/ch11/0c42109a22ff.svg) |
| 11 | 两种模型的使用期总费用 | [11-15](part03-sequences-attention/chapter11/11-15.md#bx-11A-cross-over) | [SVG](../assets/tikz/ch11/446151c8231a.svg) |
| 11 | 深度选择和专家选择的联合记录 | [11-18](part03-sequences-attention/chapter11/11-18.md#fig-d11-depth) | [SVG](../assets/tikz/ch11/8f1270a86273.svg) |
| 11 | 带一个共享专家的稀疏前馈子层 | [11-19](part03-sequences-attention/chapter11/11-19.md#fig-d11b-core) | [SVG](../assets/tikz/ch11/21656b644603.svg) |
| 11 | 按专家排序只改变请求在存储器中的次序 | [11-20](part03-sequences-attention/chapter11/11-20.md#fig-d11b-order) | [SVG](../assets/tikz/ch11/3ce762eff1fe.svg) |
| 11 | 两种单专家门控的输出 | [11-21](part03-sequences-attention/chapter11/11-21.md#bx-11B-jump) | [SVG](../assets/tikz/ch11/606167376a1c.svg) |
| 11 | 固定容量与按实际行数开块 | [11-22](part03-sequences-attention/chapter11/11-22.md#fig-d11b-pad) | [SVG](../assets/tikz/ch11/df836f7009bd.svg) |
| 11 | 比例反馈的线性化模型，取 $u_{-1}=u_0=1$、 $h=5/4$ | [11-25](part03-sequences-attention/chapter11/11-25.md#fig-d11b-delay) | [SVG](../assets/tikz/ch11/a11b915711e5.svg) |
| 11 | 两个专家位于同一远端设备 | [11-27](part03-sequences-attention/chapter11/11-27.md#fig-d11b-return) | [SVG](../assets/tikz/ch11/2c6b778cf734.svg) |
| 12 | 上图沿时间展开一维卷积，先看青色一行，再将窗口向右移一格看金色一行 | [12-05](part03-sequences-attention/chapter12/12-05.md#fig-d12-window) | [SVG](../assets/tikz/ch12/9b122b932b3c.svg) |
| 12 | 按时间切开计算图 | [12-06](part03-sequences-attention/chapter12/12-06.md#fig-d12-half) | [SVG](../assets/tikz/ch12/e346b77d7b70.svg) |
| 12 | 以一个头为例展示矩阵状态序列层 | [12-08](part03-sequences-attention/chapter12/12-08.md#fig-d12a-controller) | [SVG](../assets/tikz/ch12/c050a2f44bed.svg) |
| 12 | 四行因果注意力的分块计算 | [12-09](part03-sequences-attention/chapter12/12-09.md#bx-12A-schedule) | [SVG](../assets/tikz/ch12/d84422a16c0a.svg) |
| 12 | 分块注意力的一次前向计算 | [12-09](part03-sequences-attention/chapter12/12-09.md#fig-d12a-warp) | [SVG](../assets/tikz/ch12/737520646bc0.svg) |
| 12 | 测试时训练层的两个时间尺度 | [12-14](part03-sequences-attention/chapter12/12-14.md#bx-12A-loops) | [SVG](../assets/tikz/ch12/09d4aa5da1b6.svg) |
| 12 | 分块递推的一对三角求解 | [12-15](part03-sequences-attention/chapter12/12-15.md#fig-d12a-adjoint) | [SVG](../assets/tikz/ch12/80d039c4a950.svg) |
| 12 | 四层模型的跨步状态 | [12-16](part03-sequences-attention/chapter12/12-16.md#bx-12A-hybrid) | [SVG](../assets/tikz/ch12/7e75517e67f5.svg) |
| 12 | 一个因果混合网络的依赖图，省略残差和前馈分支 | [12-19](part03-sequences-attention/chapter12/12-19.md#fig-d12-reach) | [SVG](../assets/tikz/ch12/53f6990f1045.svg) |
| 12 | 完整注意力的只读历史与循环层的可变状态 | [12-19](part03-sequences-attention/chapter12/12-19.md#fig-d12-suffix) | [SVG](../assets/tikz/ch12/06da78009a4e.svg) |

## 第 4 篇　训练算法与计算性能

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 13 | 成本相同的三种分层抽样 | [13-15](part04-training-performance/chapter13/13-15.md#fig-d9a-allocation) | [SVG](../assets/tikz/ch13/5fab5ccc501d.svg) |
| 13 | 从同一条预热后的平稳路径出发，各用两步衰减得到两份模型 | [13-19](part04-training-performance/chapter13/13-19.md#bx-9A-branch) | [SVG](../assets/tikz/ch13/28c39127d638.svg) |
| 16 | 用两层条件频数演示密度比 | [16-02](part04-training-performance/chapter16/16-02.md#fig-d41-tpe) | [SVG](../assets/tikz/ch16/9457bb13eff2.svg) |
| 16 | 非最终层级的两种控制流程 | [16-05](part04-training-performance/chapter16/16-05.md#fig-d41-policy) | [SVG](../assets/tikz/ch16/ee58783f0e82.svg) |
| 16 | 对到达下一层所需的新增轮数计费 | [16-05](part04-training-performance/chapter16/16-05.md#fig-d41-work) | [SVG](../assets/tikz/ch16/7da9ae7818a8.svg) |

## 第 5 篇　从线性代数到优化理论

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 19 | 一个线性层的反向传播与 Muon 型更新 | [19-08](part05-optimization-math/chapter19/19-08.md#fig-d35a-signal) | [SVG](../assets/tikz/ch19/33fc64c62c20.svg) |
| 19 | 同一块动量的两种变换 | [19-12](part05-optimization-math/chapter19/19-12.md#fig-d35a-qkv) | [SVG](../assets/tikz/ch19/f90c31c7fa2f.svg) |

## 第 6 篇　概率、信息与统计学习

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 21 | 分层变分自编码器的训练计算图 | [21-09](part06-probability-statistics/chapter21/21-09.md#fig-d37a-ladder) | [SVG](../assets/tikz/ch21/327b6d466b99.svg) |
| 22 | 宽度为三的平方逼近网络 | [22-02](part06-probability-statistics/chapter22/22-02.md#fig-d56-acc) | [SVG](../assets/tikz/ch22/4ee47495ccac.svg) |

## 第 7 篇　结构化推断与不确定性

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 23 | 频谱序列到链式后验的模型架构 | [23-07](part07-structured-inference/chapter23/23-07.md#fig-d57-encoder) | [SVG](../assets/tikz/ch23/674e3c14a720.svg) |
| 24 | 从同一个全连接网络构造两个核 | [24-02](part07-structured-inference/chapter24/24-02.md#fig-d40-tangent) | [SVG](../assets/tikz/ch24/19bc81aab72d.svg) |
| 24 | 一个两输出的线性模型 | [24-03](part07-structured-inference/chapter24/24-03.md#fig-d40-coreg) | [SVG](../assets/tikz/ch24/35186d26b525.svg) |
| 24 | 同一模型的前向滤波与后向平滑 | [24-03](part07-structured-inference/chapter24/24-03.md#fig-d40-smooth) | [SVG](../assets/tikz/ch24/47ad620389b9.svg) |
| 25 | 重复测量的分组结构 | [25-01](part07-structured-inference/chapter25/25-01.md#fig-d54-repeated) | [SVG](../assets/tikz/ch25/53e35a55ceb0.svg) |
| 25 | 共享层两个坐标的反向计算 | [25-02](part07-structured-inference/chapter25/25-02.md#fig-d54-derivatives) | [SVG](../assets/tikz/ch25/3147825f9f63.svg) |
| 25 | 有两个分量的混合密度网络 | [25-02](part07-structured-inference/chapter25/25-02.md#fig-d54-mixture) | [SVG](../assets/tikz/ch25/f1bc7b21d13a.svg) |
| 25 | 线性输出层对一次测量的反应 | [25-03](part07-structured-inference/chapter25/25-03.md#fig-d54-ellipse) | [SVG](../assets/tikz/ch25/06443b3b2ddc.svg) |

## 第 9 篇　从使用语言模型到预训练

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 28 | 混合解码器在共同前缀之后分支 | [28-02](part09-language-models/chapter28/28-02.md#fig-d18-shared) | [SVG](../assets/tikz/ch28/e16cc9195ecb.svg) |
| 28 | 给定标题时的条件生成模型 | [28-04](part09-language-models/chapter28/28-04.md#fig-d18-latent) | [SVG](../assets/tikz/ch28/0bf33bae510c.svg) |
| 28 | 以新闻为重抽样单位的一次示意 | [28-06](part09-language-models/chapter28/28-06.md#fig-d18-groups) | [SVG](../assets/tikz/ch28/76cf8c129869.svg) |
| 28 | 联合效应都等于 $1$ 的两个系统 | [28-07](part09-language-models/chapter28/28-07.md#fig-d18-four) | [SVG](../assets/tikz/ch28/83bf334bd1de.svg) |
| 29 | 查询沿行、键沿列排列，着色单元允许参与注意力 | [29-03](part09-language-models/chapter29/29-03.md#fig-d19-visible) | [SVG](../assets/tikz/ch29/44ecda9cc6d8.svg) |
| 29 | 双编码器的一次批内比较 | [29-04](part09-language-models/chapter29/29-04.md#fig-d19-many) | [SVG](../assets/tikz/ch29/ea69dc059570.svg) |
| 29 | 多向量检索的后期交互计算图 | [29-05](part09-language-models/chapter29/29-05.md#fig-d19-colbert) | [SVG](../assets/tikz/ch29/52f661286891.svg) |
| 29 | 在解码器中融合证据 | [29-17](part09-language-models/chapter29/29-17.md#fig-d19-fid) | [SVG](../assets/tikz/ch29/8afe61c91e4d.svg) |
| 29 | 两种检索增强生成的隐变量模型 | [29-18](part09-language-models/chapter29/29-18.md#fig-d19-dag) | [SVG](../assets/tikz/ch29/3a055d4ae9eb.svg) |
| 30 | 分层核查的另一组教学数据 | [30-03](part09-language-models/chapter30/30-03.md#fig-d20-audit) | [SVG](../assets/tikz/ch30/aa1edc2d8013.svg) |
| 31 | 由结构保证的几种守恒量 | [31-03](part09-language-models/chapter31/31-03.md#fig-d21-gram) | [SVG](../assets/tikz/ch31/fc0e6169e246.svg) |
| 31 | 一对位置在一组注意力头中的计算 | [31-03](part09-language-models/chapter31/31-03.md#fig-d21-group) | [SVG](../assets/tikz/ch31/f3ee8c156bf5.svg) |
| 31 | 推理需求增加时的等质量选择 | [31-07](part09-language-models/chapter31/31-07.md#fig-d21-bound) | [SVG](../assets/tikz/ch31/4e92631855f1.svg) |

## 第 10 篇　训练硬件与分布式并行

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 32 | 分块矩阵乘法的一次迭代 | [32-03](part10-hardware-parallel/chapter32/32-03.md#fig-d22-tile) | [SVG](../assets/tikz/ch32/2c9f72a24747.svg) |
| 33 | 三个等大块的前向传播 | [33-02](part10-hardware-parallel/chapter33/33-02.md#bx-23-prefetch) | [SVG](../assets/tikz/ch33/a0de72e11ad9.svg) |
| 33 | 八路张量并行中的分组查询注意力 | [33-03](part10-hardware-parallel/chapter33/33-03.md#fig-d23-heads) | [SVG](../assets/tikz/ch33/82530c04da86.svg) |
| 33 | 八个位置、四个进程的因果注意力 | [33-05](part10-hardware-parallel/chapter33/33-05.md#bx-23-zigzag) | [SVG](../assets/tikz/ch33/47eb77591425.svg) |
| 33 | 同一注意力行的前向分块与反向汇集 | [33-05](part10-hardware-parallel/chapter33/33-05.md#fig-d23-row) | [SVG](../assets/tikz/ch33/84b7e9997f85.svg) |
| 33 | 同一输入分成路由与专家两条计算路径 | [33-06](part10-hardware-parallel/chapter33/33-06.md#fig-d23-gate) | [SVG](../assets/tikz/ch33/3076b2d004a7.svg) |

## 第 11 篇　从示范、偏好与验证中学习

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 34 | 条内数字为样例数，色块的宽度为监督词元数 | [34-03](part11-preference-verification/chapter34/34-03.md#bx-24-match) | [SVG](../assets/tikz/ch34/1d61c86ebb2e.svg) |
| 34 | 量化投影的两个使用时刻 | [34-05](part11-preference-verification/chapter34/34-05.md#fig-d24-quantpath) | [SVG](../assets/tikz/ch34/b1b63ae4529e.svg) |
| 34 | 两个解码块的理想化时间线 | [34-06](part11-preference-verification/chapter34/34-06.md#fig-d24-time) | [SVG](../assets/tikz/ch34/031b49a1f4c7.svg) |
| 34 | 两单元网络在 $x=1$、目标值为 1 时的解析损失 | [34-07](part11-preference-verification/chapter34/34-07.md#bx-24-barrier) | [SVG](../assets/tikz/ch34/2c78f93514a6.svg) |
| 35 | 成对输入共用一套打分网络 | [35-01](part11-preference-verification/chapter35/35-01.md#fig-d25-scorer) | [SVG](../assets/tikz/ch35/d8c3d7d33882.svg) |
| 36 | 学生的一个解码块 | [36-01](part11-preference-verification/chapter36/36-01.md#fig-d26-block) | [SVG](../assets/tikz/ch36/aa11fc462f1d.svg) |
| 36 | 四种分配方式的示意 | [36-06](part11-preference-verification/chapter36/36-06.md#fig-budget-axes) | [SVG](../assets/tikz/ch36/a6454815d695.svg) |

## 第 12 篇　压缩、推理与架构权衡

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 37 | 门控网络中相邻投影的配对缩放 | [37-02](part12-compression-inference/chapter37/37-02.md#fig-d28-pair) | [SVG](../assets/tikz/ch37/dafcb777d8e2.svg) |
| 37 | 层重构中参照值的两种来源 | [37-03](part12-compression-inference/chapter37/37-03.md#fig-d28-objective) | [SVG](../assets/tikz/ch37/3bd7d9d2274c.svg) |
| 37 | 正交改写后的残差块 | [37-04](part12-compression-inference/chapter37/37-04.md#bx-28-rotmap) | [SVG](../assets/tikz/ch37/6990438eba7e.svg) |
| 37 | 两表加性量化的一次内积查表 | [37-07](part12-compression-inference/chapter37/37-07.md#fig-d28-lookup) | [SVG](../assets/tikz/ch37/e8f63f8ae63c.svg) |
| 38 | 同一个查询分给两个线程块 | [38-02](part12-compression-inference/chapter38/38-02.md#bx-29-splitfig) | [SVG](../assets/tikz/ch38/8ee78c98e243.svg) |
| 38 | 一个 `Q4_0` 权重块与 `Q8_0` 激活块的点积 | [38-08](part12-compression-inference/chapter38/38-08.md#bx-29-blockdot) | [SVG](../assets/tikz/ch38/97ef241d17af.svg) |
| 38 | 两行权重同时使用两个激活块 | [38-08](part12-compression-inference/chapter38/38-08.md#fig-d29-intdot) | [SVG](../assets/tikz/ch38/273f1c8bc4ae.svg) |
| 38 | 生成一轮时的数据流 | [38-09](part12-compression-inference/chapter38/38-09.md#bx-29-whole) | [SVG](../assets/tikz/ch38/0c63b76c0220.svg) |
| 39 | 按步起点预留物理块 | [39-03](part12-compression-inference/chapter39/39-03.md#fig-d30-life) | [SVG](../assets/tikz/ch39/e0baeb542c0e.svg) |
| 39 | 按目的进程去重的专家分发示意 | [39-07](part12-compression-inference/chapter39/39-07.md#bx-30-dispatch) | [SVG](../assets/tikz/ch39/b8b58bfff32e.svg) |
| 39 | 三行展开为六项，按专家置换，再按原行累加 | [39-07](part12-compression-inference/chapter39/39-07.md#fig-d30-ep) | [SVG](../assets/tikz/ch39/3452fb3218d2.svg) |
| 39 | 逐层交接 | [39-08](part12-compression-inference/chapter39/39-08.md#bx-30-overlap) | [SVG](../assets/tikz/ch39/8372373e33e5.svg) |
| 40 | 两种块选择会给出不同答案 | [40-05](part12-compression-inference/chapter40/40-05.md#bx-31-selection) | [SVG](../assets/tikz/ch40/758cb89b3afa.svg) |
| 40 | H-Net 一层分块的标量演算 | [40-08](part12-compression-inference/chapter40/40-08.md#fig-d31-hnet) | [SVG](../assets/tikz/ch40/17a7b3c33e40.svg) |

## 第 13 篇　智能体与可验证推理

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 41 | 使用扩展输出层的因果解码器 | [41-01](part13-agents-reasoning/chapter41/41-01.md#fig-d27-backbone) | [SVG](../assets/tikz/ch41/577063c8aca0.svg) |
| 41 | 智能体循环 | [41-03](part13-agents-reasoning/chapter41/41-03.md#bx-27-loop) | [SVG](../assets/tikz/ch41/ea8f78e3c0a2.svg) |
| 42 | 用途条件下的双编码器 | [42-03](part13-agents-reasoning/chapter42/42-03.md#fig-d43-towers) | [SVG](../assets/tikz/ch42/13adf6c4968c.svg) |
| 42 | 通知 C 的示意图 | [42-04](part13-agents-reasoning/chapter42/42-04.md#fig-add-chart) | [SVG](../assets/tikz/ch42/bca833b8d8f3.svg) |
| 42 | 在解码器中联合阅读三段材料 | [42-04](part13-agents-reasoning/chapter42/42-04.md#fig-d43-fid) | [SVG](../assets/tikz/ch42/4637c99febcd.svg) |
| 42 | 两次寻址的键值记忆网络 | [42-12](part13-agents-reasoning/chapter42/42-12.md#fig-d43-memread) | [SVG](../assets/tikz/ch42/5b3009f09950.svg) |
| 42 | 近邻对语言模型的两种影响 | [42-12](part13-agents-reasoning/chapter42/42-12.md#fig-d43-neighbors) | [SVG](../assets/tikz/ch42/b3d1f82f713e.svg) |
| 43 | 共享语言模型和局部候选读出头 | [43-01](part13-agents-reasoning/chapter43/43-01.md#fig-d44-reader) | [SVG](../assets/tikz/ch43/32ffed607a98.svg) |
| 43 | 有向通信图上的单头注意力和残差更新 | [43-03](part13-agents-reasoning/chapter43/43-03.md#fig-d44-attention) | [SVG](../assets/tikz/ch43/7ed484125b19.svg) |
| 43 | 两位成员的单调混合网络 | [43-05](part13-agents-reasoning/chapter43/43-05.md#fig-d44-mixer) | [SVG](../assets/tikz/ch43/3787cd91735c.svg) |
| 44 | 共享的集合编码器和两个预测头 | [44-02](part13-agents-reasoning/chapter44/44-02.md#fig-d45-encoder) | [SVG](../assets/tikz/ch44/a7408d5f1ad5.svg) |
| 45 | 以证据为键和值、以断言为查询的单头判别层 | [45-03](part13-agents-reasoning/chapter45/45-03.md#fig-d46-claim) | [SVG](../assets/tikz/ch45/dd5bd4d290bf.svg) |
| 46 | AlphaProof 共享编码与双输出架构 | [46-05](part13-agents-reasoning/chapter46/46-05.md#fig-d84-proofnet) | [SVG](../assets/tikz/ch46/a3752ed5fbd0.svg) |
| 46 | AlphaTensor 的三网格网络 | [46-06](part13-agents-reasoning/chapter46/46-06.md#fig-d84-tensor) | [SVG](../assets/tikz/ch46/ee810495cdad.svg) |
| 46 | 三条线上的固定比较网络 | [46-07](part13-agents-reasoning/chapter46/46-07.md#fig-84-sort) | [SVG](../assets/tikz/ch46/3e5d18cd0b25.svg) |

## 第 14 篇　表示学习、迁移与语言应用

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 47 | 线性自编码器中权重共享的两次使用 | [47-01](part14-representation-transfer/chapter47/47-01.md#fig-d47-shared) | [SVG](../assets/tikz/ch47/e3cbd7b86999.svg) |
| 47 | 一轮迭代软阈值的计算图及二维例子 | [47-04](part14-representation-transfer/chapter47/47-04.md#fig-d47-ista) | [SVG](../assets/tikz/ch47/43e8dbc5457e.svg) |
| 47 | 一次向量量化的取值和梯度分配 | [47-06](part14-representation-transfer/chapter47/47-06.md#fig-d47-vq-paths) | [SVG](../assets/tikz/ch47/cde7ab6ee696.svg) |
| 48 | 教学用视觉编码器与三种用途 | [48-01](part14-representation-transfer/chapter48/48-01.md#fig-d48-backbone) | [SVG](../assets/tikz/ch48/900ad1f14640.svg) |
| 48 | 虚线框给出裁剪范围，右侧为放大示意 | [48-02](part14-representation-transfer/chapter48/48-02.md#fig-48-views) | [SVG](../assets/tikz/ch48/34a35433f887.svg) |
| 48 | 十六块中只选四块 | [48-05](part14-representation-transfer/chapter48/48-05.md#fig-48-mask) | [SVG](../assets/tikz/ch48/397a7bc47c45.svg) |
| 48 | 四块编码、十六块解码的遮蔽自编码器 | [48-05](part14-representation-transfer/chapter48/48-05.md#fig-d48-mae) | [SVG](../assets/tikz/ch48/b38105ceffe4.svg) |
| 48 | 查询一张图时可比较模型分歧，查询一批时还要处理重复信息 | [48-07](part14-representation-transfer/chapter48/48-07.md#fig-d48-selection) | [SVG](../assets/tikz/ch48/4dc977722f28.svg) |
| 48 | 同一编码器的两种线性评估 | [48-08](part14-representation-transfer/chapter48/48-08.md#fig-d48-heads) | [SVG](../assets/tikz/ch48/a6ab0ac0e990.svg) |
| 49 | 第二个残差块中的空间取样和通道投影 | [49-02](part14-representation-transfer/chapter49/49-02.md#fig-d49-project) | [SVG](../assets/tikz/ch49/8a0d1fd9e5c9.svg) |
| 49 | 在残差块之间混合单样本风格统计量 | [49-06](part14-representation-transfer/chapter49/49-06.md#fig-d49-mix) | [SVG](../assets/tikz/ch49/8f692b936bb2.svg) |
| 50 | 四块卷积和两个分类头 | [50-02](part14-representation-transfer/chapter50/50-02.md#fig-d50-trunk) | [SVG](../assets/tikz/ch50/8b13c2014049.svg) |
| 50 | 只更新头的内层与两条主干求导路径 | [50-05](part14-representation-transfer/chapter50/50-05.md#fig-d50-anil) | [SVG](../assets/tikz/ch50/23e967fff0b2.svg) |
| 50 | 同册两个查询共用前缀的注意力掩码与一个预归一化块 | [50-07](part14-representation-transfer/chapter50/50-07.md#fig-d50-prefix) | [SVG](../assets/tikz/ch50/7079bb53083e.svg) |
| 51 | 从钟声的交叉熵回传到两个共享卷积核 | [51-01](part14-representation-transfer/chapter51/51-01.md#fig-d51-gates) | [SVG](../assets/tikz/ch51/f2b01714bc4c.svg) |
| 51 | 用当前输入约束旧输出的蒸馏网络 | [51-04](part14-representation-transfer/chapter51/51-04.md#fig-d51-distill) | [SVG](../assets/tikz/ch51/4c2f519f8d41.svg) |
| 51 | 学习第三个任务时的渐进式网络 | [51-06](part14-representation-transfer/chapter51/51-06.md#fig-d51-columns) | [SVG](../assets/tikz/ch51/76f440c83b3a.svg) |
| 51 | 词元监督与注意力中的低秩增量 | [51-07](part14-representation-transfer/chapter51/51-07.md#fig-d51-causal) | [SVG](../assets/tikz/ch51/ea650572b181.svg) |
| 51 | 一条记录在检索与学习系统中的影响路径 | [51-08](part14-representation-transfer/chapter51/51-08.md#fig-d51-dependency) | [SVG](../assets/tikz/ch51/32e4d9630f1c.svg) |
| 52 | 一小段尺寸说明的软对齐示意 | [52-01](part14-representation-transfer/chapter52/52-01.md#fig-86-weights) | [SVG](../assets/tikz/ch52/afb505a743e2.svg) |
| 52 | 带软对齐的单步循环解码器 | [52-01](part14-representation-transfer/chapter52/52-01.md#fig-d86-gated) | [SVG](../assets/tikz/ch52/b44f8342562c.svg) |
| 52 | 同一个模型的两种学习任务 | [52-03](part14-representation-transfer/chapter52/52-03.md#fig-86-mbart) | [SVG](../assets/tikz/ch52/ead52484f3aa.svg) |
| 52 | 句向量蒸馏和双语检索 | [52-04](part14-representation-transfer/chapter52/52-04.md#fig-d86-mining) | [SVG](../assets/tikz/ch52/1c1a3740c2f6.svg) |
| 52 | NLLB 稀疏模型的层间分布及一处专家前馈计算 | [52-04](part14-representation-transfer/chapter52/52-04.md#fig-d86-sparse) | [SVG](../assets/tikz/ch52/5b5778e193b6.svg) |
| 52 | 利用前句消解指代的双路编码器 | [52-05](part14-representation-transfer/chapter52/52-05.md#fig-d86-context) | [SVG](../assets/tikz/ch52/72a6d5112e6a.svg) |
| 52 | 原始 COMET 的有参考回归结构 | [52-06](part14-representation-transfer/chapter52/52-06.md#fig-d86-comet) | [SVG](../assets/tikz/ch52/1cb0209025ea.svg) |
| 53 | 双向循环编码器与线性链标签层 | [53-01](part14-representation-transfer/chapter53/53-01.md#fig-d87-encoder) | [SVG](../assets/tikz/ch53/f6f72b578237.svg) |
| 53 | 逐类型跨度读出层 | [53-05](part14-representation-transfer/chapter53/53-05.md#fig-d87-gp) | [SVG](../assets/tikz/ch53/02eac5feb36f.svg) |
| 53 | 三元得分模型在两个版次上的联合概率切片 | [53-07](part14-representation-transfer/chapter53/53-07.md#fig-d87-parity) | [SVG](../assets/tikz/ch53/3371aa4240f8.svg) |

## 第 15 篇　图、推荐与结构化数据

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 54 | 带独立通道权重的一层 | [54-03](part15-graph-recommendation/chapter54/54-03.md#fig-d60-layer) | [SVG](../assets/tikz/ch54/06e10bb47a0b.svg) |
| 54 | 图卷积与带初始信号的两次传播 | [54-04](part15-graph-recommendation/chapter54/54-04.md#fig-d60-propagate) | [SVG](../assets/tikz/ch54/04590683e259.svg) |
| 54 | 以 $B,C$ 为种子的两层依赖图 | [54-05](part15-graph-recommendation/chapter54/54-05.md#fig-d60-blocks) | [SVG](../assets/tikz/ch54/b707740a0eb6.svg) |
| 54 | 两种图 Transformer 的数据依赖 | [54-09](part15-graph-recommendation/chapter54/54-09.md#fig-d60-gps) | [SVG](../assets/tikz/ch54/37ac4c20a5ae.svg) |
| 54 | 一层关系图卷积与 DistMult 解码器 | [54-11](part15-graph-recommendation/chapter54/54-11.md#fig-d60-rgcn) | [SVG](../assets/tikz/ch54/31e970b86120.svg) |
| 55 | 带残差的 EGNN 层 | [55-04](part15-graph-recommendation/chapter55/55-04.md#fig-d61-egnn) | [SVG](../assets/tikz/ch55/b83fe78d0259.svg) |
| 55 | Equiformer 的图注意力内部结构 | [55-06](part15-graph-recommendation/chapter55/55-06.md#fig-d61-equiformer) | [SVG](../assets/tikz/ch55/a8590f2aa7d0.svg) |
| 55 | 双头等变注意力的通道安排 | [55-06](part15-graph-recommendation/chapter55/55-06.md#fig-d61-heads) | [SVG](../assets/tikz/ch55/323bb2f8b924.svg) |
| 56 | Caser 的两种卷积读取同一段历史 | [56-07](part15-graph-recommendation/chapter56/56-07.md#fig-d42-conv) | [SVG](../assets/tikz/ch56/27773f754d45.svg) |
| 56 | 全空间多任务模型的一种简化画法 | [56-08](part15-graph-recommendation/chapter56/56-08.md#fig-d42-esmm) | [SVG](../assets/tikz/ch56/7ce8c34e15ba.svg) |
| 56 | 采用低秩权重的一个交叉层 | [56-10](part15-graph-recommendation/chapter56/56-10.md#fig-d42-cross) | [SVG](../assets/tikz/ch56/0c4db6283f52.svg) |
| 57 | 三个字段的 DLRM 计算图 | [57-02](part15-graph-recommendation/chapter57/57-02.md#fig-d85-gram) | [SVG](../assets/tikz/ch57/0938309d1bd5.svg) |
| 57 | 两层 LightGCN 的计算与块矩阵 | [57-03](part15-graph-recommendation/chapter57/57-03.md#fig-d85-lightgcn) | [SVG](../assets/tikz/ch57/340f8d487058.svg) |
| 57 | 采用共享书目表的 SASRec 型序列网络 | [57-04](part15-graph-recommendation/chapter57/57-04.md#fig-d85-sas) | [SVG](../assets/tikz/ch57/541f5c8ef498.svg) |
| 57 | 书 $B$ 的两级量化及训练支路 | [57-05](part15-graph-recommendation/chapter57/57-05.md#fig-d85-quant) | [SVG](../assets/tikz/ch57/84bdaa95cb6a.svg) |
| 57 | 以两本已读书预测 $C$ 的 TIGER 型编码器和解码器 | [57-05](part15-graph-recommendation/chapter57/57-05.md#fig-d85-tiger) | [SVG](../assets/tikz/ch57/c15e8625e81b.svg) |
| 58 | FT-Transformer 的列编码、残差层与二分类读出 | [58-04](part15-graph-recommendation/chapter58/58-04.md#fig-d63-ft) | [SVG](../assets/tikz/ch58/0c581f357274.svg) |
| 58 | TabICL 分类模型的三个计算阶段 | [58-08](part15-graph-recommendation/chapter58/58-08.md#fig-d63-tabicl) | [SVG](../assets/tikz/ch58/cd1d5c7eed3a.svg) |
| 58 | TabPFN 的两条注意力轴与跨行加性掩码 | [58-08](part15-graph-recommendation/chapter58/58-08.md#fig-d63-tabpfn) | [SVG](../assets/tikz/ch58/96ef6b1519e0.svg) |
| 59 | N-BEATS 的两个块 | [59-03](part15-graph-recommendation/chapter59/59-03.md#fig-d62-nbeats) | [SVG](../assets/tikz/ch59/735f0fcfab30.svg) |
| 59 | 高斯自回归模型的两种计算 | [59-04](part15-graph-recommendation/chapter59/59-04.md#fig-d62-deepar) | [SVG](../assets/tikz/ch59/0e186b320aa8.svg) |
| 59 | 当 $L=8,P=4,S=2$ 时，原序列只能切出三块 | [59-05](part15-graph-recommendation/chapter59/59-05.md#fig-62-patch) | [SVG](../assets/tikz/ch59/74952bd47c0c.svg) |
| 59 | 同一段三通道、八时点历史的两种注意力轴 | [59-05](part15-graph-recommendation/chapter59/59-05.md#fig-d62-axis) | [SVG](../assets/tikz/ch59/b808698587ad.svg) |
| 59 | CSDI 的条件去噪结构 | [59-06](part15-graph-recommendation/chapter59/59-06.md#fig-d62-csdi) | [SVG](../assets/tikz/ch59/c6d447bd7cf5.svg) |
| 59 | 考虑送达和模型计算时间的滚动回放 | [59-08](part15-graph-recommendation/chapter59/59-08.md#fig-d62-pipeline) | [SVG](../assets/tikz/ch59/3b604354c983.svg) |
| 59 | Chronos-2 的时间注意力和组内注意力 | [59-09](part15-graph-recommendation/chapter59/59-09.md#fig-d62-chronos) | [SVG](../assets/tikz/ch59/ddcd4de8cdb1.svg) |

## 第 16 篇　连续动力学与生成机制

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 61 | 两列自回归生成器的打分与采样 | [61-01](part16-dynamics-generation/chapter61/61-01.md#fig-d58-autoreg) | [SVG](../assets/tikz/ch61/79b082675e87.svg) |
| 61 | 二次解码器造成的双峰后验 | [61-02](part16-dynamics-generation/chapter61/61-02.md#fig-d58-bimodal) | [SVG](../assets/tikz/ch61/1219d8cfc2d7.svg) |
| 61 | 对角高斯编码器和固定方差解码器 | [61-02](part16-dynamics-generation/chapter61/61-02.md#fig-d58-vae) | [SVG](../assets/tikz/ch61/1e2167a5ea04.svg) |
| 61 | 两处量化和两阶段生成 | [61-04](part16-dynamics-generation/chapter61/61-04.md#fig-d58-vq) | [SVG](../assets/tikz/ch61/1342b25971fa.svg) |
| 61 | 同一个耦合层走一个来回 | [61-05](part16-dynamics-generation/chapter61/61-05.md#fig-58-couple) | [SVG](../assets/tikz/ch61/d035d8231063.svg) |
| 61 | 交替掩码的两层仿射耦合网络 | [61-05](part16-dynamics-generation/chapter61/61-05.md#fig-d58-coupling) | [SVG](../assets/tikz/ch61/5e4728546bc4.svg) |
| 61 | 带二次参考项的能量模型 | [61-07](part16-dynamics-generation/chapter61/61-07.md#fig-d58-energy) | [SVG](../assets/tikz/ch61/adbbce0d912d.svg) |
| 62 | 六格网络在原始颜色坐标下的拓扑和权重 | [62-02](part16-dynamics-generation/chapter62/62-02.md#fig-d77-wiring) | [SVG](../assets/tikz/ch62/269af6057ad9.svg) |
| 62 | 相同的 $6,4,2$ 层宽可以对应不同的概率结构 | [62-06](part16-dynamics-generation/chapter62/62-06.md#fig-d77-layers) | [SVG](../assets/tikz/ch62/df24772b9fb5.svg) |
| 63 | 一套常用 FID 特征提取器的末端，展开 Inception-v3 的最后一个混合模块 | [63-07](part16-dynamics-generation/chapter63/63-07.md#fig-d16a-incept) | [SVG](../assets/tikz/ch63/a877a13fec8e.svg) |
| 64 | 以 DiT-XL/2 为例展开一个去噪块和输出接口 | [64-09](part16-dynamics-generation/chapter64/64-09.md#fig-d17a-dit) | [SVG](../assets/tikz/ch64/e0e59629c836.svg) |
| 64 | 一个中间 MM-DiT 块的两条参数分支 | [64-16](part16-dynamics-generation/chapter64/64-16.md#fig-d17a-joint) | [SVG](../assets/tikz/ch64/256bd19f6d7a.svg) |
| 64 | 用同一个模型计算两个半步和一个整步 | [64-18](part16-dynamics-generation/chapter64/64-18.md#fig-d17a-compose) | [SVG](../assets/tikz/ch64/fc9a7d81ccbb.svg) |
| 64 | 将等价前缀合并后的有限状态生成器 | [64-22](part16-dynamics-generation/chapter64/64-22.md#fig-d17b-state) | [SVG](../assets/tikz/ch64/df1a1c5aeeb1.svg) |
| 64 | 取两张不同指令时的一组示意时间 | [64-23](part16-dynamics-generation/chapter64/64-23.md#fig-d17b-tree) | [SVG](../assets/tikz/ch64/c8ef029a48d6.svg) |
| 64 | 三次局部去噪与一次块间递推 | [64-30](part16-dynamics-generation/chapter64/64-30.md#fig-d17b-statecache) | [SVG](../assets/tikz/ch64/cc43688cf7fd.svg) |
| 65 | 已对齐输入上的双路门控残差块 | [65-02](part16-dynamics-generation/chapter65/65-02.md#fig-d78-twostacks) | [SVG](../assets/tikz/ch65/cea7cd64b5b2.svg) |
| 65 | WaveNet 在同一输出时刻的残差块与读出网络 | [65-04](part16-dynamics-generation/chapter65/65-04.md#fig-d78-wave) | [SVG](../assets/tikz/ch65/d22c7d8abb56.svg) |
| 65 | 两层离散潜变量模型的两条路径 | [65-05](part16-dynamics-generation/chapter65/65-05.md#fig-d78-hier) | [SVG](../assets/tikz/ch65/a6a68946b1a6.svg) |
| 66 | 两份输入在每一层的可见性 | [66-03](part16-dynamics-generation/chapter66/66-03.md#fig-d79-blockmask) | [SVG](../assets/tikz/ch66/1643ff5bf0be.svg) |
| 66 | 用两层草稿网络示意 DFlash 的特征通路 | [66-04](part16-dynamics-generation/chapter66/66-04.md#fig-d79-dflash) | [SVG](../assets/tikz/ch66/1d567770f354.svg) |
| 66 | MAR 上下文网络与条件多层感知机 | [66-05](part16-dynamics-generation/chapter66/66-05.md#fig-d79-mararch) | [SVG](../assets/tikz/ch66/2c122d8c8ca7.svg) |
| 66 | 重叠帧的采样点对齐和 DiffAR 式条件残差层 | [66-07](part16-dynamics-generation/chapter66/66-07.md#fig-d79-wave) | [SVG](../assets/tikz/ch66/7bac5239e7d4.svg) |

## 第 17 篇　视觉、语音与多模态学习

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 67 | 原始 DETR 的数据流 | [67-02](part17-multimodal/chapter67/67-02.md#fig-d64-detr) | [SVG](../assets/tikz/ch67/5a69762305d2.svg) |
| 67 | 两层覆盖同一画面，蓝点表示同一个参考点，箭头指向金色采样点 | [67-03](part17-multimodal/chapter67/67-03.md#fig-64-grid) | [SVG](../assets/tikz/ch67/4d9e7b51d749.svg) |
| 67 | 多尺度可变形注意力的值、位置与权重 | [67-03](part17-multimodal/chapter67/67-03.md#fig-d64-ms) | [SVG](../assets/tikz/ch67/1ad4366aa492.svg) |
| 67 | Mask2Former 一层的特征路径 | [67-04](part17-multimodal/chapter67/67-04.md#fig-d64-mask2) | [SVG](../assets/tikz/ch67/bfc130cf74ef.svg) |
| 68 | MVSNet 由多幅图估计一张深度图的结构 | [68-02](part17-multimodal/chapter68/68-02.md#fig-d66-mvs) | [SVG](../assets/tikz/ch68/f20153e5ad95.svg) |
| 68 | 用第一层深度观测构造截断距离 | [68-03](part17-multimodal/chapter68/68-03.md#fig-d66-tsdf) | [SVG](../assets/tikz/ch68/c9a81ffb5cba.svg) |
| 68 | 带观察方向分支的 NeRF 多层感知机 | [68-05](part17-multimodal/chapter68/68-05.md#fig-d66-nerf) | [SVG](../assets/tikz/ch68/6e0f93f436c9.svg) |
| 68 | 三个高斯的图块登记、排序和逐像素合成 | [68-06](part17-multimodal/chapter68/68-06.md#fig-d66-tiles) | [SVG](../assets/tikz/ch68/db3c72f4bd94.svg) |
| 68 | 形变网络将当前采样位置映回规范空间 | [68-07](part17-multimodal/chapter68/68-07.md#fig-d66-deform) | [SVG](../assets/tikz/ch68/db28625b15e2.svg) |
| 68 | VGGT 的交替注意力与各输出支路 | [68-08](part17-multimodal/chapter68/68-08.md#fig-d66-vggt) | [SVG](../assets/tikz/ch68/7f26b0f0d000.svg) |
| 69 | 沿扫描线观察卷积的方向选择性 | [69-02](part17-multimodal/chapter69/69-02.md#fig-d65-trace) | [SVG](../assets/tikz/ch69/54d52c8d97b1.svg) |
| 69 | 预测缺失表征的计算图 | [69-03](part17-multimodal/chapter69/69-03.md#fig-d65-teacher) | [SVG](../assets/tikz/ch69/9f27db895cc2.svg) |
| 69 | 首帧单独保留的时间压缩和层内缓存 | [69-06](part17-multimodal/chapter69/69-06.md#fig-d65-vae) | [SVG](../assets/tikz/ch69/4a10245f8ea9.svg) |
| 69 | 条件视频 Transformer 的主要数据路径 | [69-06](part17-multimodal/chapter69/69-06.md#fig-d65-wani) | [SVG](../assets/tikz/ch69/b460ca315b7a.svg) |
| 70 | 截窗与频率扩散 | [70-01](part17-multimodal/chapter70/70-01.md#fig-d67-bins) | [SVG](../assets/tikz/ch70/f78ebdca7b04.svg) |
| 70 | 两级时间卷积与波形上的覆盖区间 | [70-02](part17-multimodal/chapter70/70-02.md#fig-d67-conv) | [SVG](../assets/tikz/ch70/24d4217b86d6.svg) |
| 70 | 注意力掩码的依赖闭包 | [70-04](part17-multimodal/chapter70/70-04.md#fig-d67-blocks) | [SVG](../assets/tikz/ch70/62e45d5f902a.svg) |
| 70 | Conformer 的残差主干和卷积模块 | [70-04](part17-multimodal/chapter70/70-04.md#fig-d67-conformer) | [SVG](../assets/tikz/ch70/e296a3f0bc06.svg) |
| 70 | 残差量化、分级生成与波形解码 | [70-06](part17-multimodal/chapter70/70-06.md#fig-d67-codec) | [SVG](../assets/tikz/ch70/3cbb344a7a6b.svg) |
| 70 | 两种声学模型的时间展开 | [70-06](part17-multimodal/chapter70/70-06.md#fig-d67-tts) | [SVG](../assets/tikz/ch70/cc810ac4b5cb.svg) |
| 70 | 条件波形模型中的门控和膨胀因果连接 | [70-06](part17-multimodal/chapter70/70-06.md#fig-d67-wavenet) | [SVG](../assets/tikz/ch70/0422e01eada1.svg) |
| 70 | 分块输入与串行计算的时间线 | [70-07](part17-multimodal/chapter70/70-07.md#fig-d67-queue) | [SVG](../assets/tikz/ch70/488efd9ba02f.svg) |
| 71 | 以 ViT 为视觉主干的 CLIP | [71-02](part17-multimodal/chapter71/71-02.md#fig-d68-clip) | [SVG](../assets/tikz/ch71/7f6bcca742ed.svg) |
| 71 | 逐位置投影接入因果语言模型 | [71-04](part17-multimodal/chapter71/71-04.md#fig-d68-prefix) | [SVG](../assets/tikz/ch71/91bb1743807e.svg) |
| 71 | Q-Former 带交叉注意力的一层与三种自注意力掩码 | [71-04](part17-multimodal/chapter71/71-04.md#fig-d68-qformer) | [SVG](../assets/tikz/ch71/f564f418d99b.svg) |
| 72 | 成对样本上的概率蒸馏 | [72-04](part17-multimodal/chapter72/72-04.md#fig-d69-teacher) | [SVG](../assets/tikz/ch72/8b920b567b26.svg) |
| 72 | 两种图像建模任务的注意力掩码 | [72-05](part17-multimodal/chapter72/72-05.md#fig-d69-mask) | [SVG](../assets/tikz/ch72/1b56f6832ef7.svg) |

## 第 18 篇　解释、干预与模型失效

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 73 | 稀疏自编码器的训练目标与保留残差的编辑 | [73-05](part18-interpretability-failure/chapter73/73-05.md#fig-d52-sae) | [SVG](../assets/tikz/ch73/8874da275786.svg) |
| 73 | 预归一化的解码器层与分支替换 | [73-06](part18-interpretability-failure/chapter73/73-06.md#fig-d52-block) | [SVG](../assets/tikz/ch73/dd7958895ebb.svg) |
| 74 | 小测副本的测量误差如何改变各层人数 | [74-02](part18-interpretability-failure/chapter74/74-02.md#fig-d59-proxy) | [SVG](../assets/tikz/ch74/8b7bb852ee2b.svg) |
| 74 | Dragonnet 的三分支结构 | [74-05](part18-interpretability-failure/chapter74/74-05.md#fig-d59-dragon) | [SVG](../assets/tikz/ch74/8e8cd1f81442.svg) |
| 74 | 隐式潜在因果模型的一条候选干预分支 | [74-06](part18-interpretability-failure/chapter74/74-06.md#fig-d59-ilcm) | [SVG](../assets/tikz/ch74/c670dc97fb2d.svg) |
| 74 | 两轮安排的部分因果路径和一个按历史更新的预测模型 | [74-07](part18-interpretability-failure/chapter74/74-07.md#fig-d59-history) | [SVG](../assets/tikz/ch74/b75e4a44a58e.svg) |
| 75 | 一个可以逐项复核的后期融合模型 | [75-07](part18-interpretability-failure/chapter75/75-07.md#fig-d53-fusion) | [SVG](../assets/tikz/ch75/d69d2482be73.svg) |

## 第 19 篇　世界模型、博弈与具身智能

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 76 | World Models 赛车模型的一次计算 | [76-03](part19-world-models-embodied/chapter76/76-03.md#fig-d70-ha) | [SVG](../assets/tikz/ch76/3c9ec8443e5b.svg) |
| 76 | 小型循环状态空间模型的内部结构 | [76-04](part19-world-models-embodied/chapter76/76-04.md#fig-d70-cell) | [SVG](../assets/tikz/ch76/a4f358f0a70a.svg) |
| 76 | 在散度超过下限时两项损失的局部计算图 | [76-06](part19-world-models-embodied/chapter76/76-06.md#fig-d70-grad) | [SVG](../assets/tikz/ch76/d95dbf2ad926.svg) |
| 76 | 移去图像解码器后的一条表示学习路径 | [76-06](part19-world-models-embodied/chapter76/76-06.md#fig-d70-redundancy) | [SVG](../assets/tikz/ch76/e3908584dc2b.svg) |
| 76 | 带动作词元的块因果预测器 | [76-07](part19-world-models-embodied/chapter76/76-07.md#fig-d70-ac) | [SVG](../assets/tikz/ch76/a4d381d83cf2.svg) |
| 77 | TD-MPC2 单任务向量网络的主要层宽 | [77-02](part19-world-models-embodied/chapter77/77-02.md#fig-d71-tdmpc) | [SVG](../assets/tikz/ch77/7f8e7204889d.svg) |
| 77 | 分块循环状态空间模型的一次转移 | [77-03](part19-world-models-embodied/chapter77/77-03.md#fig-d71-rssm) | [SVG](../assets/tikz/ch77/da2deeeb3e4a.svg) |
| 77 | 用两段不等长的控制记录训练粗模型，再由同一表征空间传递子目标 | [77-07](part19-world-models-embodied/chapter77/77-07.md#fig-d71-hwm) | [SVG](../assets/tikz/ch77/4d598dd1ab29.svg) |
| 78 | 一个时空块的读取范围与残差连接 | [78-02](part19-world-models-embodied/chapter78/78-02.md#fig-d72-stblock) | [SVG](../assets/tikz/ch78/bb25a4cc77c0.svg) |
| 78 | 生成器串行推进两帧，解码器可与下一帧的生成重叠 | [78-07](part19-world-models-embodied/chapter78/78-07.md#fig-d72-latency) | [SVG](../assets/tikz/ch78/a8fee7a4b49f.svg) |
| 79 | 一个简化的一维条件去噪网络 | [79-04](part19-world-models-embodied/chapter79/79-04.md#fig-d73-unet) | [SVG](../assets/tikz/ch79/5b4205c68be4.svg) |
| 79 | 以 Octo 的模块化设计为例[D9] | [79-07](part19-world-models-embodied/chapter79/79-07.md#fig-d73-octo) | [SVG](../assets/tikz/ch79/c11973620d4c.svg) |
| 80 | 原版 AlphaGo 的两种深层网络，按比赛版本的通道宽度示意 [P12] | [80-02](part19-world-models-embodied/chapter80/80-02.md#fig-d83-go) | [SVG](../assets/tikz/ch80/a09e71a6babf.svg) |
| 80 | AlphaGo Zero 的联合网络，略去批量轴 [P13] | [80-03](part19-world-models-embodied/chapter80/80-03.md#fig-d83-res) | [SVG](../assets/tikz/ch80/ac1c4e284a77.svg) |
| 80 | AlphaStar 的主要模块与信息流 [P15] | [80-05](part19-world-models-embodied/chapter80/80-05.md#fig-d83-star) | [SVG](../assets/tikz/ch80/36c438ba9a28.svg) |
| 80 | DeepStack 的分组估值网络与零和校正 [D7] | [80-07](part19-world-models-embodied/chapter80/80-07.md#fig-d83-deep) | [SVG](../assets/tikz/ch80/e51b14269692.svg) |

## 第 20 篇　科学计算与结构预测

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 81 | 两层隐藏特征的坐标网络与残差计算 | [81-03](part20-science/chapter81/81-03.md#fig-d74-ad) | [SVG](../assets/tikz/ch81/917f32269590.svg) |
| 81 | 同一张预测偏差矩阵向两张网络传回的梯度 | [81-05](part20-science/chapter81/81-05.md#fig-d74-backward) | [SVG](../assets/tikz/ch81/4bf45b2e4aac.svg) |
| 81 | 一维傅里叶神经算子的整体结构与中间一层 | [81-06](part20-science/chapter81/81-06.md#fig-d74-fno) | [SVG](../assets/tikz/ch81/2263f682d2e1.svg) |
| 81 | 移动窗口与带时间条件的残差块 | [81-08](part20-science/chapter81/81-08.md#fig-d74-window) | [SVG](../assets/tikz/ch81/02acea419e08.svg) |
| 82 | NequIP 型相互作用层中一组允许的耦合路径 | [82-03](part20-science/chapter82/82-03.md#fig-d75-irreps) | [SVG](../assets/tikz/ch82/d4210187dec0.svg) |
| 82 | MACE 消息、更新与逐层读出 | [82-03](part20-science/chapter82/82-03.md#fig-d75-mace) | [SVG](../assets/tikz/ch82/ee4785d238ce.svg) |
| 82 | SchNet 相互作用块的两条输入路径与残差 | [82-03](part20-science/chapter82/82-03.md#fig-d75-sch) | [SVG](../assets/tikz/ch82/f4e50fcd160a.svg) |
| 82 | 等变图注意力的一种构造 | [82-04](part20-science/chapter82/82-04.md#fig-75-attention) | [SVG](../assets/tikz/ch82/fbe0f981c954.svg) |
| 82 | 从嵌入进入一个 Equiformer 型注意力块 | [82-04](part20-science/chapter82/82-04.md#fig-d75-heads) | [SVG](../assets/tikz/ch82/b650f0ae5415.svg) |
| 82 | 两条示意谐势 | [82-05](part20-science/chapter82/82-05.md#fig-75-curves) | [SVG](../assets/tikz/ch82/4cac24c482d5.svg) |
| 82 | CHGNet 中的两张图、一个交互块和整网读出 | [82-08](part20-science/chapter82/82-08.md#fig-d75-chg) | [SVG](../assets/tikz/ch82/40766efe6809.svg) |
| 82 | 二元体系的示意凸包 | [82-09](part20-science/chapter82/82-09.md#fig-75-hull) | [SVG](../assets/tikz/ch82/09f27f9ed501.svg) |
| 83 | 第一代方法的卷积与两次优化 | [83-02](part20-science/chapter83/83-02.md#fig-d80-cnn) | [SVG](../assets/tikz/ch83/6c490ad03718.svg) |
| 83 | 一个 Evoformer 块的两路信息及末块的去向 | [83-03](part20-science/chapter83/83-03.md#fig-80-evo) | [SVG](../assets/tikz/ch83/b04cb374957d.svg) |
| 83 | 单链 Evoformer 主干块的计算次序 | [83-03](part20-science/chapter83/83-03.md#fig-d80-stack) | [SVG](../assets/tikz/ch83/037fd9b9f2df.svg) |
| 83 | AF2 单链结构模块的一次迭代 | [83-04](part20-science/chapter83/83-04.md#fig-d80-fold) | [SVG](../assets/tikz/ch83/9681ef1a55dc.svg) |
| 83 | AF3 去噪模块的主要信息通路 | [83-06](part20-science/chapter83/83-06.md#fig-80-denoise) | [SVG](../assets/tikz/ch83/bae0822dcf0b.svg) |
| 83 | AF3 的比对模块与 Pairformer | [83-06](part20-science/chapter83/83-06.md#fig-d80-pairformer) | [SVG](../assets/tikz/ch83/19ef05c1cdd8.svg) |
| 84 | 强约束四维变分同化的三时次计算图 | [84-01](part20-science/chapter84/84-01.md#fig-d81-adjoint) | [SVG](../assets/tikz/ch84/4539010e2738.svg) |
| 84 | FourCastNet 的分块、频域混合与输出 | [84-02](part20-science/chapter84/84-02.md#fig-d81-afno) | [SVG](../assets/tikz/ch84/0d590b393dc6.svg) |
| 84 | GraphCast 的局部连边示意 | [84-03](part20-science/chapter84/84-03.md#fig-81-graph) | [SVG](../assets/tikz/ch84/b045da987dbe.svg) |
| 84 | GraphCast 一步预报的结构 | [84-03](part20-science/chapter84/84-03.md#fig-d81-graph) | [SVG](../assets/tikz/ch84/599fc0143143.svg) |
| 84 | NowcastNet 的两部分结构 | [84-08](part20-science/chapter84/84-08.md#fig-d81-nowcast) | [SVG](../assets/tikz/ch84/466f53faffb0.svg) |
| 84 | Aurora 的气压层聚合、三维主干与高空量解码 | [84-09](part20-science/chapter84/84-09.md#fig-d81-aurora) | [SVG](../assets/tikz/ch84/9a746fda0ad0.svg) |
| 85 | 复卷积的实数计算图 | [85-03](part20-science/chapter85/85-03.md#fig-d82-complex) | [SVG](../assets/tikz/ch85/e062b00292c3.svg) |
| 85 | 学习型原始对偶方法的单层简图 | [85-04](part20-science/chapter85/85-04.md#fig-82-primaldual) | [SVG](../assets/tikz/ch85/79b2381351ec.svg) |
| 85 | 学习型原始对偶网络的一次状态更新 | [85-04](part20-science/chapter85/85-04.md#fig-d82-lpd) | [SVG](../assets/tikz/ch85/39e07ac97d72.svg) |
| 85 | 端到端变分网络的频率域级联 | [85-04](part20-science/chapter85/85-04.md#fig-d82-varnet) | [SVG](../assets/tikz/ch85/3b686abff705.svg) |

## 第 21 篇　隐私、公平与上线维护

| 章 | 图示说明 | 所在节 | 原图 |
|---:|---|---|---|
| 86 | 按参数块展开单人梯度 | [86-03](part21-privacy-fairness/chapter86/86-03.md#fig-d55-gradients) | [SVG](../assets/tikz/ch86/87e38bd3e213.svg) |
| 86 | 共享隐表示和两个校内输出层 | [86-05](part21-privacy-fairness/chapter86/86-05.md#fig-d55-heads) | [SVG](../assets/tikz/ch86/85994e25e595.svg) |
| 87 | 录音分流候选网络 | [87-03](part21-privacy-fairness/chapter87/87-03.md#fig-d76-network) | [SVG](../assets/tikz/ch87/2c2a2d9b85d4.svg) |
| 87 | 一个共享卷积核在五帧序列上的响应 | [87-03](part21-privacy-fairness/chapter87/87-03.md#fig-d76-window) | [SVG](../assets/tikz/ch87/bdbe554e8546.svg) |
