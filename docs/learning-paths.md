# 按研究方向划分的学习路线

全书 **21 篇 · 87 章** 体量很大，不必从头读到尾。本页按研究方向给出 7 条推荐路线：
每条路线把章节分成若干阶段，给出阅读顺序与理由；章号链接到对应章首页，点击后可进入各节。
路线只表示**推荐学习顺序**，不是硬性先修要求——有基础的读者可以按需跳读。

> 配套页面：[知识图谱与先修关系](knowledge-graph.md) · [模型架构图索引](architecture-index.md) ·
> [经典论文与章节对应表](classic-papers.md) · [数学公式速查](math-cheatsheet.md) · [完整目录](contents.md)

## 路线速览

| 路线 | 适合谁 | 建议周数 | 阶段数 |
|---|---|---|---:|
| [路线 A：大模型与智能体全栈](#llm) | 希望系统理解并动手构建大语言模型、微调对齐、推理部署与智能体的读者。 | 建议 16–24 周（视基础可跳过前半段） | 6 |
| [路线 B：计算机视觉与多模态生成](#vision) | 做视觉、视频、三维与生成模型，或希望转向多模态大模型的读者。 | 建议 14–20 周 | 5 |
| [路线 C：强化学习、世界模型与具身智能](#rl) | 研究决策智能、机器人、游戏博弈与世界模型的读者。 | 建议 14–20 周 | 5 |
| [路线 D：大模型系统与高效推理](#systems) | 关注训练/推理工程、硬件、分布式并行与模型压缩的读者。 | 建议 12–18 周 | 5 |
| [路线 E：数学基础与理论](#math) | 希望补牢数学、读懂证明与推导，或为研究新方法做准备的读者。 | 建议 12–16 周（可与任何应用路线并行） | 5 |
| [路线 F：科学智能、几何深度学习与分子](#science) | 对 AI for Science、分子/材料、蛋白质、天气与几何深度学习感兴趣的读者。 | 建议 14–18 周 | 5 |
| [路线 G：可信、安全与上线维护](#trust) | 关注模型可靠性、可解释性、隐私公平与生产运维的读者。 | 建议 10–14 周 | 5 |

<a id="llm"></a>

## 路线 A：大模型与智能体全栈

**适合读者**：希望系统理解并动手构建大语言模型、微调对齐、推理部署与智能体的读者。

**目标**：从数学与神经网络基础出发，走通 Transformer → 预训练 → 微调/对齐 → 推理与系统 → 智能体与记忆的完整链路。

**建议节奏**：建议 16–24 周（视基础可跳过前半段）

~~~mermaid
flowchart TB
    S1["基础数学与神经网络<br/>第1章 第17章 第18章 第2章…"]
    S2["序列、注意力与 Transformer<br/>第9章 第10章 第11章 第12章…"]
    S1 --> S2
    S3["语言模型数据与预训练<br/>第28章 第29章 第30章 第31章"]
    S2 --> S3
    S4["微调、偏好对齐与推理<br/>第34章 第35章 第46章"]
    S3 --> S4
    S5["训练系统与高效推理<br/>第14章 第32章 第33章 第36章…"]
    S4 --> S5
    S6["智能体、记忆与工具<br/>第41章 第42章 第43章 第44章…"]
    S5 --> S6
~~~

### 阶段 1　基础数学与神经网络

张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 17 | [17 线性代数](part05-optimization-math/chapter17/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |
| 5 | [5 计算](part01-foundations/chapter05/README.md) | 张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。 |

### 阶段 2　序列、注意力与 Transformer

从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 9 | [9 序列模型](part03-sequences-attention/chapter09/README.md) | 从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。 |
| 10 | [10 注意力](part03-sequences-attention/chapter10/README.md) | 从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。 |
| 11 | [11 Transformer](part03-sequences-attention/chapter11/README.md) | 从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。 |
| 12 | [12 状态空间模型](part03-sequences-attention/chapter12/README.md) | 从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。 |
| 40 | [40 进阶架构](part12-compression-inference/chapter40/README.md) | 从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。 |

### 阶段 3　语言模型数据与预训练

分词与数据混合、编码器表示、预训练目标与扩展规律。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 28 | [28 使用预训练语言模型](part09-language-models/chapter28/README.md) | 分词与数据混合、编码器表示、预训练目标与扩展规律。 |
| 29 | [29 编码器、嵌入与检索](part09-language-models/chapter29/README.md) | 分词与数据混合、编码器表示、预训练目标与扩展规律。 |
| 30 | [30 语言模型的数据](part09-language-models/chapter30/README.md) | 分词与数据混合、编码器表示、预训练目标与扩展规律。 |
| 31 | [31 预训练](part09-language-models/chapter31/README.md) | 分词与数据混合、编码器表示、预训练目标与扩展规律。 |

### 阶段 4　微调、偏好对齐与推理

参数高效微调、RLHF/DPO 偏好优化、推理模型与验证器。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 34 | [34 微调](part11-preference-verification/chapter34/README.md) | 参数高效微调、RLHF/DPO 偏好优化、推理模型与验证器。 |
| 35 | [35 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | 参数高效微调、RLHF/DPO 偏好优化、推理模型与验证器。 |
| 46 | [46 数学推理、形式验证与算法发现](part13-agents-reasoning/chapter46/README.md) | 参数高效微调、RLHF/DPO 偏好优化、推理模型与验证器。 |

### 阶段 5　训练系统与高效推理

硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 14 | [14 计算性能](part04-training-performance/chapter14/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 32 | [32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 33 | [33 超越单节点的并行](part10-hardware-parallel/chapter33/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 36 | [36 蒸馏与推理](part11-preference-verification/chapter36/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 37 | [37 模型压缩](part12-compression-inference/chapter37/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 38 | [38 高效推理](part12-compression-inference/chapter38/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |
| 39 | [39 推理服务系统](part12-compression-inference/chapter39/README.md) | 硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。 |

### 阶段 6　智能体、记忆与工具

工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 41 | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | 工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。 |
| 42 | [42 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md) | 工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。 |
| 43 | [43 多智能体协作](part13-agents-reasoning/chapter43/README.md) | 工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。 |
| 44 | [44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | 工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。 |
| 45 | [45 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md) | 工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。 |

<a id="vision"></a>

## 路线 B：计算机视觉与多模态生成

**适合读者**：做视觉、视频、三维与生成模型，或希望转向多模态大模型的读者。

**目标**：掌握卷积/注意力视觉骨干，再延伸到检测分割、视频、三维、扩散与多模态对齐。

**建议节奏**：建议 14–20 周

~~~mermaid
flowchart TB
    S1["基础与卷积网络<br/>第1章 第2章 第3章 第4章…"]
    S2["注意力与 Transformer 视觉<br/>第10章 第11章 第12章 第48章…"]
    S1 --> S2
    S3["检测、分割、三维与视频<br/>第67章 第68章 第69章"]
    S2 --> S3
    S4["生成模型与多模态<br/>第47章 第60章 第61章 第63章…"]
    S3 --> S4
    S5["语音、语言-视觉与应用<br/>第70章 第71章 第72章 第85章"]
    S4 --> S5
~~~

### 阶段 1　基础与卷积网络

反向传播与优化基础，卷积、现代骨干与经典视觉任务。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 5 | [5 计算](part01-foundations/chapter05/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 6 | [6 卷积神经网络](part02-vision/chapter06/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 7 | [7 现代卷积神经网络](part02-vision/chapter07/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |
| 8 | [8 计算机视觉](part02-vision/chapter08/README.md) | 反向传播与优化基础，卷积、现代骨干与经典视觉任务。 |

### 阶段 2　注意力与 Transformer 视觉

自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 10 | [10 注意力](part03-sequences-attention/chapter10/README.md) | 自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。 |
| 11 | [11 Transformer](part03-sequences-attention/chapter11/README.md) | 自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。 |
| 12 | [12 状态空间模型](part03-sequences-attention/chapter12/README.md) | 自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。 |
| 48 | [48 自监督预训练与半监督学习](part14-representation-transfer/chapter48/README.md) | 自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。 |
| 49 | [49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | 自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。 |

### 阶段 3　检测、分割、三维与视频

现代检测与可提示分割、神经渲染与三维视觉、视频理解与生成。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 67 | [67 现代目标检测与可提示分割](part17-multimodal/chapter67/README.md) | 现代检测与可提示分割、神经渲染与三维视觉、视频理解与生成。 |
| 68 | [68 三维视觉与神经渲染](part17-multimodal/chapter68/README.md) | 现代检测与可提示分割、神经渲染与三维视觉、视频理解与生成。 |
| 69 | [69 视频理解与视频生成](part17-multimodal/chapter69/README.md) | 现代检测与可提示分割、神经渲染与三维视觉、视频理解与生成。 |

### 阶段 4　生成模型与多模态

自编码器、扩散/流匹配、自回归生成与混合生成范式。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 47 | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 60 | [60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 61 | [61 隐变量生成模型、可逆流与能量模型](part16-dynamics-generation/chapter61/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 63 | [63 生成对抗网络](part16-dynamics-generation/chapter63/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 64 | [64 扩散模型](part16-dynamics-generation/chapter64/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 65 | [65 图像与声音的自回归生成](part16-dynamics-generation/chapter65/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |
| 66 | [66 自回归扩散与分块生成](part16-dynamics-generation/chapter66/README.md) | 自编码器、扩散/流匹配、自回归生成与混合生成范式。 |

### 阶段 5　语音、语言-视觉与应用

语音与音频表示、跨模态对齐、融合生成与成像逆问题。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 70 | [70 语音识别、音频表示与合成](part17-multimodal/chapter70/README.md) | 语音与音频表示、跨模态对齐、融合生成与成像逆问题。 |
| 71 | [71 视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md) | 语音与音频表示、跨模态对齐、融合生成与成像逆问题。 |
| 72 | [72 多模态融合、生成与交互](part17-multimodal/chapter72/README.md) | 语音与音频表示、跨模态对齐、融合生成与成像逆问题。 |
| 85 | [85 成像逆问题与学习重建](part20-science/chapter85/README.md) | 语音与音频表示、跨模态对齐、融合生成与成像逆问题。 |

<a id="rl"></a>

## 路线 C：强化学习、世界模型与具身智能

**适合读者**：研究决策智能、机器人、游戏博弈与世界模型的读者。

**目标**：从强化学习基础与优化理论走到深度 RL、世界模型、具身智能与博弈搜索。

**建议节奏**：建议 14–20 周

~~~mermaid
flowchart TB
    S1["数学与学习基础<br/>第1章 第2章 第4章 第18章…"]
    S2["强化学习基础<br/>第26章 第27章 第13章"]
    S1 --> S2
    S3["偏好优化与智能体<br/>第35章 第41章 第43章 第44章…"]
    S2 --> S3
    S4["动力学与世界模型<br/>第60章 第76章 第77章 第78章"]
    S3 --> S4
    S5["具身智能与博弈<br/>第71章 第79章 第80章"]
    S4 --> S5
~~~

### 阶段 1　数学与学习基础

概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |
| 19 | [19 优化](part05-optimization-math/chapter19/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | 概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。 |

### 阶段 2　强化学习基础

MDP、值函数/策略梯度、DQN/PPO 等深度强化学习算法。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 26 | [26 强化学习](part08-reinforcement-control/chapter26/README.md) | MDP、值函数/策略梯度、DQN/PPO 等深度强化学习算法。 |
| 27 | [27 深度强化学习](part08-reinforcement-control/chapter27/README.md) | MDP、值函数/策略梯度、DQN/PPO 等深度强化学习算法。 |
| 13 | [13 优化算法](part04-training-performance/chapter13/README.md) | MDP、值函数/策略梯度、DQN/PPO 等深度强化学习算法。 |

### 阶段 3　偏好优化与智能体

RLHF/DPO、工具使用、多智能体、搜索与自我改进。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 35 | [35 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | RLHF/DPO、工具使用、多智能体、搜索与自我改进。 |
| 41 | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | RLHF/DPO、工具使用、多智能体、搜索与自我改进。 |
| 43 | [43 多智能体协作](part13-agents-reasoning/chapter43/README.md) | RLHF/DPO、工具使用、多智能体、搜索与自我改进。 |
| 44 | [44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | RLHF/DPO、工具使用、多智能体、搜索与自我改进。 |
| 45 | [45 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md) | RLHF/DPO、工具使用、多智能体、搜索与自我改进。 |

### 阶段 4　动力学与世界模型

ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 60 | [60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。 |
| 76 | [76 世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md) | ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。 |
| 77 | [77 世界模型（二）想象、搜索与长程决策](part19-world-models-embodied/chapter77/README.md) | ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。 |
| 78 | [78 世界模型（三）可交互视频与模拟环境](part19-world-models-embodied/chapter78/README.md) | ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。 |

### 阶段 5　具身智能与博弈

视觉语言动作模型、具身智能以及 AlphaGo 到隐藏信息博弈。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 71 | [71 视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md) | 视觉语言动作模型、具身智能以及 AlphaGo 到隐藏信息博弈。 |
| 79 | [79 具身智能与视觉语言动作模型](part19-world-models-embodied/chapter79/README.md) | 视觉语言动作模型、具身智能以及 AlphaGo 到隐藏信息博弈。 |
| 80 | [80 从 AlphaGo 到隐藏信息博弈](part19-world-models-embodied/chapter80/README.md) | 视觉语言动作模型、具身智能以及 AlphaGo 到隐藏信息博弈。 |

<a id="systems"></a>

## 路线 D：大模型系统与高效推理

**适合读者**：关注训练/推理工程、硬件、分布式并行与模型压缩的读者。

**目标**：理解算力、显存、带宽与通信约束，掌握并行训练、压缩、高效推理与服务系统。

**建议节奏**：建议 12–18 周

~~~mermaid
flowchart TB
    S1["系统预备<br/>第1章 第4章 第5章 第14章…"]
    S2["硬件与单机内存<br/>第32章 第13章 第20章"]
    S1 --> S2
    S3["分布式并行训练<br/>第33章"]
    S2 --> S3
    S4["压缩与高效推理<br/>第37章 第36章 第38章"]
    S3 --> S4
    S5["推理服务与微调部署<br/>第39章 第34章 第35章"]
    S4 --> S5
~~~

### 阶段 1　系统预备

张量/计算图、框架机制、数值分析、性能剖析与优化基础。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 5 | [5 计算](part01-foundations/chapter05/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 14 | [14 计算性能](part04-training-performance/chapter14/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 15 | [15 深度学习工具](part04-training-performance/chapter15/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 17 | [17 线性代数](part05-optimization-math/chapter17/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |
| 19 | [19 优化](part05-optimization-math/chapter19/README.md) | 张量/计算图、框架机制、数值分析、性能剖析与优化基础。 |

### 阶段 2　硬件与单机内存

加速器、内存层级、roofline 与数值精度。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 32 | [32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md) | 加速器、内存层级、roofline 与数值精度。 |
| 13 | [13 优化算法](part04-training-performance/chapter13/README.md) | 加速器、内存层级、roofline 与数值精度。 |
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | 加速器、内存层级、roofline 与数值精度。 |

### 阶段 3　分布式并行训练

数据/张量/流水线/专家并行与通信拓扑。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 33 | [33 超越单节点的并行](part10-hardware-parallel/chapter33/README.md) | 数据/张量/流水线/专家并行与通信拓扑。 |

### 阶段 4　压缩与高效推理

量化/剪枝、蒸馏、KV 缓存管理、投机解码与批处理。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 37 | [37 模型压缩](part12-compression-inference/chapter37/README.md) | 量化/剪枝、蒸馏、KV 缓存管理、投机解码与批处理。 |
| 36 | [36 蒸馏与推理](part11-preference-verification/chapter36/README.md) | 量化/剪枝、蒸馏、KV 缓存管理、投机解码与批处理。 |
| 38 | [38 高效推理](part12-compression-inference/chapter38/README.md) | 量化/剪枝、蒸馏、KV 缓存管理、投机解码与批处理。 |

### 阶段 5　推理服务与微调部署

调度与 PagedAttention 式服务、微调与对齐的工程化。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 39 | [39 推理服务系统](part12-compression-inference/chapter39/README.md) | 调度与 PagedAttention 式服务、微调与对齐的工程化。 |
| 34 | [34 微调](part11-preference-verification/chapter34/README.md) | 调度与 PagedAttention 式服务、微调与对齐的工程化。 |
| 35 | [35 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | 调度与 PagedAttention 式服务、微调与对齐的工程化。 |

<a id="math"></a>

## 路线 E：数学基础与理论

**适合读者**：希望补牢数学、读懂证明与推导，或为研究新方法做准备的读者。

**目标**：把线性代数、微积分与自动微分、优化、概率统计、信息论与动力学串成一条理论主线。

**建议节奏**：建议 12–16 周（可与任何应用路线并行）

~~~mermaid
flowchart TB
    S1["线性代数与微积分<br/>第17章 第18章"]
    S2["优化理论<br/>第19章 第22章"]
    S1 --> S2
    S3["概率统计与信息论<br/>第20章 第21章 第23章 第24章…"]
    S2 --> S3
    S4["动力学、流与扩散<br/>第60章"]
    S3 --> S4
    S5["理论应用与科学计算<br/>第2章 第3章 第4章 第47章…"]
    S4 --> S5
~~~

### 阶段 1　线性代数与微积分

矩阵分解、谱理论、SVD、梯度/Jacobian/Hessian 与反向模式自动微分。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 17 | [17 线性代数](part05-optimization-math/chapter17/README.md) | 矩阵分解、谱理论、SVD、梯度/Jacobian/Hessian 与反向模式自动微分。 |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | 矩阵分解、谱理论、SVD、梯度/Jacobian/Hessian 与反向模式自动微分。 |

### 阶段 2　优化理论

凸性、光滑/强凸、条件数、动量/二阶方法与随机优化收敛。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 19 | [19 优化](part05-optimization-math/chapter19/README.md) | 凸性、光滑/强凸、条件数、动量/二阶方法与随机优化收敛。 |
| 22 | [22 深度网络的表达、优化与泛化](part06-probability-statistics/chapter22/README.md) | 凸性、光滑/强凸、条件数、动量/二阶方法与随机优化收敛。 |

### 阶段 3　概率统计与信息论

指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | 指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。 |
| 21 | [21 信息论与散度](part06-probability-statistics/chapter21/README.md) | 指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。 |
| 23 | [23 概率图模型与结构化推断](part07-structured-inference/chapter23/README.md) | 指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。 |
| 24 | [24 高斯过程](part07-structured-inference/chapter24/README.md) | 指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。 |
| 25 | [25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md) | 指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。 |

### 阶段 4　动力学、流与扩散

ODE/SDE、连续性方程、score 与概率流。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 60 | [60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | ODE/SDE、连续性方程、score 与概率流。 |

### 阶段 5　理论应用与科学计算

回到线性模型、泛化、表示学习与神经算子。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | 回到线性模型、泛化、表示学习与神经算子。 |
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | 回到线性模型、泛化、表示学习与神经算子。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 回到线性模型、泛化、表示学习与神经算子。 |
| 47 | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | 回到线性模型、泛化、表示学习与神经算子。 |
| 81 | [81 科学机器学习与神经算子](part20-science/chapter81/README.md) | 回到线性模型、泛化、表示学习与神经算子。 |

<a id="science"></a>

## 路线 F：科学智能、几何深度学习与分子

**适合读者**：对 AI for Science、分子/材料、蛋白质、天气与几何深度学习感兴趣的读者。

**目标**：掌握图/等变网络与生成动力学，再进入分子表示、蛋白质结构、神经算子与气象预报。

**建议节奏**：建议 14–18 周

~~~mermaid
flowchart TB
    S1["基础与表示<br/>第1章 第2章 第3章 第4章…"]
    S2["图与几何深度学习<br/>第54章 第55章 第82章"]
    S1 --> S2
    S3["动力学与生成<br/>第60章 第64章 第85章"]
    S2 --> S3
    S4["科学应用<br/>第81章 第83章 第84章 第70章"]
    S3 --> S4
    S5["信号与数据基础<br/>第59章 第58章"]
    S4 --> S5
~~~

### 阶段 1　基础与表示

微积分、概率、优化与自编码器基础。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | 微积分、概率、优化与自编码器基础。 |
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | 微积分、概率、优化与自编码器基础。 |
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | 微积分、概率、优化与自编码器基础。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 微积分、概率、优化与自编码器基础。 |
| 5 | [5 计算](part01-foundations/chapter05/README.md) | 微积分、概率、优化与自编码器基础。 |
| 17 | [17 线性代数](part05-optimization-math/chapter17/README.md) | 微积分、概率、优化与自编码器基础。 |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | 微积分、概率、优化与自编码器基础。 |
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | 微积分、概率、优化与自编码器基础。 |
| 47 | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | 微积分、概率、优化与自编码器基础。 |

### 阶段 2　图与几何深度学习

图神经网络、等变网络与分子/材料几何表示。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 54 | [54 图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md) | 图神经网络、等变网络与分子/材料几何表示。 |
| 55 | [55 几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md) | 图神经网络、等变网络与分子/材料几何表示。 |
| 82 | [82 分子与材料的几何表示学习](part20-science/chapter82/README.md) | 图神经网络、等变网络与分子/材料几何表示。 |

### 阶段 3　动力学与生成

SDE/流匹配、扩散模型与成像逆问题。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 60 | [60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | SDE/流匹配、扩散模型与成像逆问题。 |
| 64 | [64 扩散模型](part16-dynamics-generation/chapter64/README.md) | SDE/流匹配、扩散模型与成像逆问题。 |
| 85 | [85 成像逆问题与学习重建](part20-science/chapter85/README.md) | SDE/流匹配、扩散模型与成像逆问题。 |

### 阶段 4　科学应用

神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 81 | [81 科学机器学习与神经算子](part20-science/chapter81/README.md) | 神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。 |
| 83 | [83 AlphaFold 与蛋白质结构预测](part20-science/chapter83/README.md) | 神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。 |
| 84 | [84 全球天气预报与地球系统建模](part20-science/chapter84/README.md) | 神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。 |
| 70 | [70 语音识别、音频表示与合成](part17-multimodal/chapter70/README.md) | 神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。 |

### 阶段 5　信号与数据基础

时间序列、表格与稀有事件处理。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 59 | [59 时间序列预测、插补与异常检测](part15-graph-recommendation/chapter59/README.md) | 时间序列、表格与稀有事件处理。 |
| 58 | [58 表格数据、不平衡分类与稀有事件](part15-graph-recommendation/chapter58/README.md) | 时间序列、表格与稀有事件处理。 |

<a id="trust"></a>

## 路线 G：可信、安全与上线维护

**适合读者**：关注模型可靠性、可解释性、隐私公平与生产运维的读者。

**目标**：覆盖校准与不确定性、对抗鲁棒、可解释与因果、持续学习、隐私公平与上线后的模型维护。

**建议节奏**：建议 10–14 周

~~~mermaid
flowchart TB
    S1["基础与风险意识<br/>第3章 第4章 第20章 第25章"]
    S2["对齐、评估与安全<br/>第34章 第35章 第41章 第43章…"]
    S1 --> S2
    S3["可解释、因果与鲁棒<br/>第73章 第74章 第75章"]
    S2 --> S3
    S4["迁移、持续学习与隐私公平<br/>第49章 第50章 第51章 第86章"]
    S3 --> S4
    S5["上线后的模型维护<br/>第87章"]
    S4 --> S5
~~~

### 阶段 1　基础与风险意识

分类损失、泛化、概率统计与风险决策。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | 分类损失、泛化、概率统计与风险决策。 |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | 分类损失、泛化、概率统计与风险决策。 |
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | 分类损失、泛化、概率统计与风险决策。 |
| 25 | [25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md) | 分类损失、泛化、概率统计与风险决策。 |

### 阶段 2　对齐、评估与安全

微调、偏好优化、智能体评估与安全。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 34 | [34 微调](part11-preference-verification/chapter34/README.md) | 微调、偏好优化、智能体评估与安全。 |
| 35 | [35 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | 微调、偏好优化、智能体评估与安全。 |
| 41 | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | 微调、偏好优化、智能体评估与安全。 |
| 43 | [43 多智能体协作](part13-agents-reasoning/chapter43/README.md) | 微调、偏好优化、智能体评估与安全。 |
| 44 | [44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | 微调、偏好优化、智能体评估与安全。 |
| 45 | [45 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md) | 微调、偏好优化、智能体评估与安全。 |

### 阶段 3　可解释、因果与鲁棒

特征归因与机制分析、因果推断、对抗鲁棒与失效分析。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 73 | [73 可解释性、特征归因与机制分析](part18-interpretability-failure/chapter73/README.md) | 特征归因与机制分析、因果推断、对抗鲁棒与失效分析。 |
| 74 | [74 因果推断与因果表示学习](part18-interpretability-failure/chapter74/README.md) | 特征归因与机制分析、因果推断、对抗鲁棒与失效分析。 |
| 75 | [75 对抗鲁棒性与模型失效分析](part18-interpretability-failure/chapter75/README.md) | 特征归因与机制分析、因果推断、对抗鲁棒与失效分析。 |

### 阶段 4　迁移、持续学习与隐私公平

领域适应、元学习、遗忘与持续学习、联邦学习与公平。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 49 | [49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | 领域适应、元学习、遗忘与持续学习、联邦学习与公平。 |
| 50 | [50 多任务、少样本与元学习](part14-representation-transfer/chapter50/README.md) | 领域适应、元学习、遗忘与持续学习、联邦学习与公平。 |
| 51 | [51 持续学习、能力保持与数据遗忘](part14-representation-transfer/chapter51/README.md) | 领域适应、元学习、遗忘与持续学习、联邦学习与公平。 |
| 86 | [86 隐私、联邦学习与群体公平](part21-privacy-fairness/chapter86/README.md) | 领域适应、元学习、遗忘与持续学习、联邦学习与公平。 |

### 阶段 5　上线后的模型维护

数据质量、监控、漂移与回滚。

| 章 | 标题 | 在路线中的作用 |
|---:|---|---|
| 87 | [87 从数据质量到上线后的模型维护](part21-privacy-fairness/chapter87/README.md) | 数据质量、监控、漂移与回滚。 |

## 如何组合路线

- **只关心大模型应用**：路线 A 的「基础数学与神经网络」可先读第 1、2、3、4、10、11 章，再进入「语言模型数据与预训练」及之后的阶段。
- **数学较弱但想做研究**：先走路线 E 前两个阶段，再回到路线 A 或 B。
- **做系统/推理工程**：路线 D 为主线，用路线 A 的「序列、注意力」与「语言模型数据」补背景。
- **做交叉学科**：路线 F 为主线，按需补路线 C 的强化学习与路线 B 的生成模型。

各章的先后依赖见 [知识图谱与先修关系](knowledge-graph.md)；机器可读版本见
[references/learning-paths.json](https://github.com/SIITW/d2l-extended/blob/main/references/learning-paths.json)。
