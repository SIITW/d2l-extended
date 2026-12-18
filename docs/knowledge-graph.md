# 全书知识图谱与先修关系

本页用图谱和查询表展示 87 章之间的**推荐先修关系**。箭头 `A → B` 表示建议先学 A 再学 B，按全书概念递进整理，并非严格定理依赖。

## 怎么读这张图

- **节点**对应章节，点击节点或下方查询表均可直达对应章首页；
- 同一概念常有多条入口（例如线性代数可从第 1.3 节或第 17 章切入），结合 [学习路线](learning-paths.md) 选一条即可。

## 域一：基础与架构主线

~~~mermaid
flowchart TD
    C1["1 预备知识"]
    C2["2 线性回归"]
    C3["3 线性分类"]
    C4["4 多层感知机"]
    C5["5 计算"]
    C6["6 卷积神经网络"]
    C7["7 现代卷积神经网络"]
    C8["8 计算机视觉"]
    C9["9 序列模型"]
    C10["10 注意力"]
    C11["11 Transformer"]
    C12["12 状态空间模型"]
    C40["40 进阶架构"]
    C47["47 自编码器与表示学习"]
    C48["48 自监督预训练与半监督学习"]
    C54["54 图神经网络与关系学习"]
    C55["55 几何深度学习与等变网络"]
    C1 --> C2
    C2 --> C3
    C2 --> C4
    C3 --> C4
    C1 --> C5
    C4 --> C5
    C4 --> C6
    C5 --> C6
    C6 --> C7
    C7 --> C8
    C4 --> C9
    C9 --> C10
    C10 --> C11
    C9 --> C12
    C10 --> C12
    C11 --> C40
    C12 --> C40
    C4 --> C47
    C6 --> C47
    C47 --> C48
    C4 --> C54
    C10 --> C54
    C6 --> C55
    C54 --> C55
    click C1 "https://siitw.github.io/d2l-extended/part01-foundations/chapter01/"
    click C2 "https://siitw.github.io/d2l-extended/part01-foundations/chapter02/"
    click C3 "https://siitw.github.io/d2l-extended/part01-foundations/chapter03/"
    click C4 "https://siitw.github.io/d2l-extended/part01-foundations/chapter04/"
    click C5 "https://siitw.github.io/d2l-extended/part01-foundations/chapter05/"
    click C6 "https://siitw.github.io/d2l-extended/part02-vision/chapter06/"
    click C7 "https://siitw.github.io/d2l-extended/part02-vision/chapter07/"
    click C8 "https://siitw.github.io/d2l-extended/part02-vision/chapter08/"
    click C9 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter09/"
    click C10 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter10/"
    click C11 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter11/"
    click C12 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter12/"
    click C40 "https://siitw.github.io/d2l-extended/part12-compression-inference/chapter40/"
    click C47 "https://siitw.github.io/d2l-extended/part14-representation-transfer/chapter47/"
    click C48 "https://siitw.github.io/d2l-extended/part14-representation-transfer/chapter48/"
    click C54 "https://siitw.github.io/d2l-extended/part15-graph-recommendation/chapter54/"
    click C55 "https://siitw.github.io/d2l-extended/part15-graph-recommendation/chapter55/"
~~~

## 域二：语言模型、系统与智能体

~~~mermaid
flowchart TD
    C10["10 注意力"]
    C11["11 Transformer"]
    C12["12 状态空间模型"]
    C28["28 使用预训练语言模型"]
    C29["29 编码器、嵌入与检索"]
    C30["30 语言模型的数据"]
    C31["31 预训练"]
    C32["32 训练与推理硬件"]
    C33["33 超越单节点的并行"]
    C34["34 微调"]
    C35["35 偏好优化与强化学习"]
    C36["36 蒸馏与推理"]
    C37["37 模型压缩"]
    C38["38 高效推理"]
    C39["39 推理服务系统"]
    C41["41 智能体与工具使用"]
    C42["42 检索、上下文与长期记忆"]
    C43["43 多智能体协作"]
    C44["44 智能体的搜索与自改进"]
    C45["45 智能体的评估与安全"]
    C46["46 数学推理、形式验证与算法发现"]
    C71["71 视觉语言模型与跨模态对齐"]
    C72["72 多模态融合、生成与交互"]
    C10 --> C11
    C10 --> C12
    C11 --> C28
    C10 --> C29
    C11 --> C29
    C28 --> C29
    C28 --> C30
    C11 --> C31
    C30 --> C31
    C32 --> C33
    C28 --> C34
    C31 --> C34
    C34 --> C35
    C34 --> C36
    C37 --> C36
    C31 --> C37
    C34 --> C37
    C32 --> C38
    C37 --> C38
    C32 --> C39
    C38 --> C39
    C28 --> C41
    C34 --> C41
    C29 --> C42
    C41 --> C42
    C41 --> C43
    C41 --> C44
    C43 --> C44
    C41 --> C45
    C43 --> C45
    C44 --> C45
    C41 --> C46
    C44 --> C46
    C11 --> C71
    C29 --> C71
    C71 --> C72
    click C10 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter10/"
    click C11 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter11/"
    click C12 "https://siitw.github.io/d2l-extended/part03-sequences-attention/chapter12/"
    click C28 "https://siitw.github.io/d2l-extended/part09-language-models/chapter28/"
    click C29 "https://siitw.github.io/d2l-extended/part09-language-models/chapter29/"
    click C30 "https://siitw.github.io/d2l-extended/part09-language-models/chapter30/"
    click C31 "https://siitw.github.io/d2l-extended/part09-language-models/chapter31/"
    click C32 "https://siitw.github.io/d2l-extended/part10-hardware-parallel/chapter32/"
    click C33 "https://siitw.github.io/d2l-extended/part10-hardware-parallel/chapter33/"
    click C34 "https://siitw.github.io/d2l-extended/part11-preference-verification/chapter34/"
    click C35 "https://siitw.github.io/d2l-extended/part11-preference-verification/chapter35/"
    click C36 "https://siitw.github.io/d2l-extended/part11-preference-verification/chapter36/"
    click C37 "https://siitw.github.io/d2l-extended/part12-compression-inference/chapter37/"
    click C38 "https://siitw.github.io/d2l-extended/part12-compression-inference/chapter38/"
    click C39 "https://siitw.github.io/d2l-extended/part12-compression-inference/chapter39/"
    click C41 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter41/"
    click C42 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter42/"
    click C43 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter43/"
    click C44 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter44/"
    click C45 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter45/"
    click C46 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter46/"
    click C71 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter71/"
    click C72 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter72/"
~~~

## 域三：生成、多模态与科学

~~~mermaid
flowchart TD
    C47["47 自编码器与表示学习"]
    C57["57 现代推荐、排序与生成式检索"]
    C59["59 时间序列预测、插补与异常检测"]
    C60["60 动力学：微分方程与生成流"]
    C61["61 隐变量生成模型、可逆流与能量模型"]
    C62["62 联想记忆、玻尔兹曼机与深度信念网络"]
    C63["63 生成对抗网络"]
    C64["64 扩散模型"]
    C65["65 图像与声音的自回归生成"]
    C66["66 自回归扩散与分块生成"]
    C67["67 现代目标检测与可提示分割"]
    C68["68 三维视觉与神经渲染"]
    C69["69 视频理解与视频生成"]
    C70["70 语音识别、音频表示与合成"]
    C71["71 视觉语言模型与跨模态对齐"]
    C72["72 多模态融合、生成与交互"]
    C81["81 科学机器学习与神经算子"]
    C82["82 分子与材料的几何表示学习"]
    C83["83 AlphaFold 与蛋白质结构预测"]
    C84["84 全球天气预报与地球系统建模"]
    C85["85 成像逆问题与学习重建"]
    C47 --> C61
    C60 --> C61
    C47 --> C62
    C47 --> C63
    C61 --> C63
    C47 --> C64
    C60 --> C64
    C63 --> C64
    C64 --> C65
    C70 --> C65
    C64 --> C66
    C65 --> C66
    C64 --> C69
    C64 --> C72
    C70 --> C72
    C71 --> C72
    C60 --> C81
    C82 --> C83
    C81 --> C84
    C64 --> C85
    C81 --> C85
    click C47 "https://siitw.github.io/d2l-extended/part14-representation-transfer/chapter47/"
    click C57 "https://siitw.github.io/d2l-extended/part15-graph-recommendation/chapter57/"
    click C59 "https://siitw.github.io/d2l-extended/part15-graph-recommendation/chapter59/"
    click C60 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter60/"
    click C61 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter61/"
    click C62 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter62/"
    click C63 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter63/"
    click C64 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter64/"
    click C65 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter65/"
    click C66 "https://siitw.github.io/d2l-extended/part16-dynamics-generation/chapter66/"
    click C67 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter67/"
    click C68 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter68/"
    click C69 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter69/"
    click C70 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter70/"
    click C71 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter71/"
    click C72 "https://siitw.github.io/d2l-extended/part17-multimodal/chapter72/"
    click C81 "https://siitw.github.io/d2l-extended/part20-science/chapter81/"
    click C82 "https://siitw.github.io/d2l-extended/part20-science/chapter82/"
    click C83 "https://siitw.github.io/d2l-extended/part20-science/chapter83/"
    click C84 "https://siitw.github.io/d2l-extended/part20-science/chapter84/"
    click C85 "https://siitw.github.io/d2l-extended/part20-science/chapter85/"
~~~

## 域四：强化学习、世界模型与可信

~~~mermaid
flowchart TD
    C13["13 优化算法"]
    C19["19 优化"]
    C20["20 概率与统计学习"]
    C25["25 预测不确定性与风险决策"]
    C26["26 强化学习"]
    C27["27 深度强化学习"]
    C35["35 偏好优化与强化学习"]
    C41["41 智能体与工具使用"]
    C44["44 智能体的搜索与自改进"]
    C45["45 智能体的评估与安全"]
    C51["51 持续学习、能力保持与数据遗忘"]
    C73["73 可解释性、特征归因与机制分析"]
    C74["74 因果推断与因果表示学习"]
    C75["75 对抗鲁棒性与模型失效分析"]
    C76["76 世界模型（一）从观测学习潜在动力学"]
    C77["77 世界模型（二）想象、搜索与长程决策"]
    C78["78 世界模型（三）可交互视频与模拟环境"]
    C79["79 具身智能与视觉语言动作模型"]
    C80["80 从 AlphaGo 到隐藏信息博弈"]
    C86["86 隐私、联邦学习与群体公平"]
    C87["87 从数据质量到上线后的模型维护"]
    C20 --> C25
    C19 --> C26
    C26 --> C27
    C26 --> C35
    C41 --> C44
    C41 --> C45
    C44 --> C45
    C20 --> C74
    C25 --> C74
    C73 --> C75
    C26 --> C76
    C27 --> C76
    C26 --> C77
    C27 --> C77
    C41 --> C77
    C76 --> C77
    C41 --> C78
    C76 --> C78
    C77 --> C78
    C27 --> C79
    C41 --> C79
    C78 --> C79
    C26 --> C80
    C27 --> C80
    C20 --> C86
    C25 --> C86
    C25 --> C87
    C45 --> C87
    C51 --> C87
    C86 --> C87
    click C13 "https://siitw.github.io/d2l-extended/part04-training-performance/chapter13/"
    click C19 "https://siitw.github.io/d2l-extended/part05-optimization-math/chapter19/"
    click C20 "https://siitw.github.io/d2l-extended/part06-probability-statistics/chapter20/"
    click C25 "https://siitw.github.io/d2l-extended/part07-structured-inference/chapter25/"
    click C26 "https://siitw.github.io/d2l-extended/part08-reinforcement-control/chapter26/"
    click C27 "https://siitw.github.io/d2l-extended/part08-reinforcement-control/chapter27/"
    click C35 "https://siitw.github.io/d2l-extended/part11-preference-verification/chapter35/"
    click C41 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter41/"
    click C44 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter44/"
    click C45 "https://siitw.github.io/d2l-extended/part13-agents-reasoning/chapter45/"
    click C51 "https://siitw.github.io/d2l-extended/part14-representation-transfer/chapter51/"
    click C73 "https://siitw.github.io/d2l-extended/part18-interpretability-failure/chapter73/"
    click C74 "https://siitw.github.io/d2l-extended/part18-interpretability-failure/chapter74/"
    click C75 "https://siitw.github.io/d2l-extended/part18-interpretability-failure/chapter75/"
    click C76 "https://siitw.github.io/d2l-extended/part19-world-models-embodied/chapter76/"
    click C77 "https://siitw.github.io/d2l-extended/part19-world-models-embodied/chapter77/"
    click C78 "https://siitw.github.io/d2l-extended/part19-world-models-embodied/chapter78/"
    click C79 "https://siitw.github.io/d2l-extended/part19-world-models-embodied/chapter79/"
    click C80 "https://siitw.github.io/d2l-extended/part19-world-models-embodied/chapter80/"
    click C86 "https://siitw.github.io/d2l-extended/part21-privacy-fairness/chapter86/"
    click C87 "https://siitw.github.io/d2l-extended/part21-privacy-fairness/chapter87/"
~~~

## 逐章先修与后继

| 章 | 标题 | 建议先修 | 直接后继 |
|---:|---|---|---|
| 1 | [1 预备知识](part01-foundations/chapter01/README.md) | — | [2](part01-foundations/chapter02/README.md)、[5](part01-foundations/chapter05/README.md)、[17](part05-optimization-math/chapter17/README.md)、[18](part05-optimization-math/chapter18/README.md)、[20](part06-probability-statistics/chapter20/README.md)、[26](part08-reinforcement-control/chapter26/README.md) |
| 2 | [2 线性回归](part01-foundations/chapter02/README.md) | [1 预备知识](part01-foundations/chapter01/README.md) | [3](part01-foundations/chapter03/README.md)、[4](part01-foundations/chapter04/README.md)、[19](part05-optimization-math/chapter19/README.md)、[26](part08-reinforcement-control/chapter26/README.md) |
| 3 | [3 线性分类](part01-foundations/chapter03/README.md) | [2 线性回归](part01-foundations/chapter02/README.md) | [4](part01-foundations/chapter04/README.md)、[56](part15-graph-recommendation/chapter56/README.md)、[58](part15-graph-recommendation/chapter58/README.md) |
| 4 | [4 多层感知机](part01-foundations/chapter04/README.md) | [2 线性回归](part01-foundations/chapter02/README.md)、[3 线性分类](part01-foundations/chapter03/README.md) | [5](part01-foundations/chapter05/README.md)、[6](part02-vision/chapter06/README.md)、[9](part03-sequences-attention/chapter09/README.md)、[13](part04-training-performance/chapter13/README.md)、[16](part04-training-performance/chapter16/README.md)、[19](part05-optimization-math/chapter19/README.md)、[22](part06-probability-statistics/chapter22/README.md)、[27](part08-reinforcement-control/chapter27/README.md)、[47](part14-representation-transfer/chapter47/README.md)、[54](part15-graph-recommendation/chapter54/README.md)、[58](part15-graph-recommendation/chapter58/README.md)、[62](part16-dynamics-generation/chapter62/README.md)、[73](part18-interpretability-failure/chapter73/README.md)、[75](part18-interpretability-failure/chapter75/README.md)、[81](part20-science/chapter81/README.md)、[83](part20-science/chapter83/README.md)、[86](part21-privacy-fairness/chapter86/README.md) |
| 5 | [5 计算](part01-foundations/chapter05/README.md) | [1 预备知识](part01-foundations/chapter01/README.md)、[4 多层感知机](part01-foundations/chapter04/README.md) | [6](part02-vision/chapter06/README.md)、[13](part04-training-performance/chapter13/README.md)、[14](part04-training-performance/chapter14/README.md)、[15](part04-training-performance/chapter15/README.md)、[32](part10-hardware-parallel/chapter32/README.md) |
| 6 | [6 卷积神经网络](part02-vision/chapter06/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[5 计算](part01-foundations/chapter05/README.md) | [7](part02-vision/chapter07/README.md)、[47](part14-representation-transfer/chapter47/README.md)、[55](part15-graph-recommendation/chapter55/README.md) |
| 7 | [7 现代卷积神经网络](part02-vision/chapter07/README.md) | [6 卷积神经网络](part02-vision/chapter06/README.md) | [8](part02-vision/chapter08/README.md)、[67](part17-multimodal/chapter67/README.md)、[68](part17-multimodal/chapter68/README.md)、[69](part17-multimodal/chapter69/README.md)、[70](part17-multimodal/chapter70/README.md)、[73](part18-interpretability-failure/chapter73/README.md)、[75](part18-interpretability-failure/chapter75/README.md)、[83](part20-science/chapter83/README.md)、[85](part20-science/chapter85/README.md) |
| 8 | [8 计算机视觉](part02-vision/chapter08/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md) | [67](part17-multimodal/chapter67/README.md)、[68](part17-multimodal/chapter68/README.md)、[69](part17-multimodal/chapter69/README.md) |
| 9 | [9 序列模型](part03-sequences-attention/chapter09/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md) | [10](part03-sequences-attention/chapter10/README.md)、[12](part03-sequences-attention/chapter12/README.md)、[28](part09-language-models/chapter28/README.md)、[30](part09-language-models/chapter30/README.md)、[53](part14-representation-transfer/chapter53/README.md)、[59](part15-graph-recommendation/chapter59/README.md)、[70](part17-multimodal/chapter70/README.md)、[84](part20-science/chapter84/README.md) |
| 10 | [10 注意力](part03-sequences-attention/chapter10/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md) | [11](part03-sequences-attention/chapter11/README.md)、[12](part03-sequences-attention/chapter12/README.md)、[29](part09-language-models/chapter29/README.md)、[52](part14-representation-transfer/chapter52/README.md)、[54](part15-graph-recommendation/chapter54/README.md) |
| 11 | [11 Transformer](part03-sequences-attention/chapter11/README.md) | [10 注意力](part03-sequences-attention/chapter10/README.md) | [28](part09-language-models/chapter28/README.md)、[29](part09-language-models/chapter29/README.md)、[31](part09-language-models/chapter31/README.md)、[40](part12-compression-inference/chapter40/README.md)、[52](part14-representation-transfer/chapter52/README.md)、[53](part14-representation-transfer/chapter53/README.md)、[67](part17-multimodal/chapter67/README.md)、[68](part17-multimodal/chapter68/README.md)、[69](part17-multimodal/chapter69/README.md)、[70](part17-multimodal/chapter70/README.md)、[71](part17-multimodal/chapter71/README.md)、[73](part18-interpretability-failure/chapter73/README.md) |
| 12 | [12 状态空间模型](part03-sequences-attention/chapter12/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[10 注意力](part03-sequences-attention/chapter10/README.md) | [40](part12-compression-inference/chapter40/README.md) |
| 13 | [13 优化算法](part04-training-performance/chapter13/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[5 计算](part01-foundations/chapter05/README.md) | [16](part04-training-performance/chapter16/README.md) |
| 14 | [14 计算性能](part04-training-performance/chapter14/README.md) | [5 计算](part01-foundations/chapter05/README.md)、[15 深度学习工具](part04-training-performance/chapter15/README.md) | [32](part10-hardware-parallel/chapter32/README.md)、[33](part10-hardware-parallel/chapter33/README.md) |
| 15 | [15 深度学习工具](part04-training-performance/chapter15/README.md) | [5 计算](part01-foundations/chapter05/README.md) | [14](part04-training-performance/chapter14/README.md)、[32](part10-hardware-parallel/chapter32/README.md) |
| 16 | [16 超参数优化](part04-training-performance/chapter16/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[13 优化算法](part04-training-performance/chapter13/README.md) | — |
| 17 | [17 线性代数](part05-optimization-math/chapter17/README.md) | [1 预备知识](part01-foundations/chapter01/README.md) | [18](part05-optimization-math/chapter18/README.md)、[19](part05-optimization-math/chapter19/README.md)、[24](part07-structured-inference/chapter24/README.md)、[60](part16-dynamics-generation/chapter60/README.md)、[82](part20-science/chapter82/README.md) |
| 18 | [18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | [1 预备知识](part01-foundations/chapter01/README.md)、[17 线性代数](part05-optimization-math/chapter17/README.md) | [19](part05-optimization-math/chapter19/README.md)、[20](part06-probability-statistics/chapter20/README.md)、[60](part16-dynamics-generation/chapter60/README.md)、[81](part20-science/chapter81/README.md) |
| 19 | [19 优化](part05-optimization-math/chapter19/README.md) | [2 线性回归](part01-foundations/chapter02/README.md)、[4 多层感知机](part01-foundations/chapter04/README.md)、[17 线性代数](part05-optimization-math/chapter17/README.md)、[18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | [22](part06-probability-statistics/chapter22/README.md)、[26](part08-reinforcement-control/chapter26/README.md) |
| 20 | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | [1 预备知识](part01-foundations/chapter01/README.md)、[18 微积分与自动微分](part05-optimization-math/chapter18/README.md) | [21](part06-probability-statistics/chapter21/README.md)、[22](part06-probability-statistics/chapter22/README.md)、[23](part07-structured-inference/chapter23/README.md)、[24](part07-structured-inference/chapter24/README.md)、[25](part07-structured-inference/chapter25/README.md)、[59](part15-graph-recommendation/chapter59/README.md)、[60](part16-dynamics-generation/chapter60/README.md)、[61](part16-dynamics-generation/chapter61/README.md)、[64](part16-dynamics-generation/chapter64/README.md)、[74](part18-interpretability-failure/chapter74/README.md)、[81](part20-science/chapter81/README.md)、[86](part21-privacy-fairness/chapter86/README.md) |
| 21 | [21 信息论与散度](part06-probability-statistics/chapter21/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | [22](part06-probability-statistics/chapter22/README.md) |
| 22 | [22 深度网络的表达、优化与泛化](part06-probability-statistics/chapter22/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[19 优化](part05-optimization-math/chapter19/README.md)、[20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[21 信息论与散度](part06-probability-statistics/chapter21/README.md) | — |
| 23 | [23 概率图模型与结构化推断](part07-structured-inference/chapter23/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | — |
| 24 | [24 高斯过程](part07-structured-inference/chapter24/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[17 线性代数](part05-optimization-math/chapter17/README.md) | [25](part07-structured-inference/chapter25/README.md) |
| 25 | [25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[24 高斯过程](part07-structured-inference/chapter24/README.md) | [74](part18-interpretability-failure/chapter74/README.md)、[86](part21-privacy-fairness/chapter86/README.md)、[87](part21-privacy-fairness/chapter87/README.md) |
| 26 | [26 强化学习](part08-reinforcement-control/chapter26/README.md) | [1 预备知识](part01-foundations/chapter01/README.md)、[2 线性回归](part01-foundations/chapter02/README.md)、[19 优化](part05-optimization-math/chapter19/README.md) | [27](part08-reinforcement-control/chapter27/README.md)、[35](part11-preference-verification/chapter35/README.md)、[76](part19-world-models-embodied/chapter76/README.md)、[77](part19-world-models-embodied/chapter77/README.md)、[80](part19-world-models-embodied/chapter80/README.md) |
| 27 | [27 深度强化学习](part08-reinforcement-control/chapter27/README.md) | [26 强化学习](part08-reinforcement-control/chapter26/README.md)、[4 多层感知机](part01-foundations/chapter04/README.md) | [76](part19-world-models-embodied/chapter76/README.md)、[77](part19-world-models-embodied/chapter77/README.md)、[79](part19-world-models-embodied/chapter79/README.md)、[80](part19-world-models-embodied/chapter80/README.md) |
| 28 | [28 使用预训练语言模型](part09-language-models/chapter28/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md) | [29](part09-language-models/chapter29/README.md)、[30](part09-language-models/chapter30/README.md)、[34](part11-preference-verification/chapter34/README.md)、[40](part12-compression-inference/chapter40/README.md)、[41](part13-agents-reasoning/chapter41/README.md)、[65](part16-dynamics-generation/chapter65/README.md) |
| 29 | [29 编码器、嵌入与检索](part09-language-models/chapter29/README.md) | [10 注意力](part03-sequences-attention/chapter10/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md)、[28 使用预训练语言模型](part09-language-models/chapter28/README.md) | [42](part13-agents-reasoning/chapter42/README.md)、[52](part14-representation-transfer/chapter52/README.md)、[53](part14-representation-transfer/chapter53/README.md)、[57](part15-graph-recommendation/chapter57/README.md)、[71](part17-multimodal/chapter71/README.md) |
| 30 | [30 语言模型的数据](part09-language-models/chapter30/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[28 使用预训练语言模型](part09-language-models/chapter28/README.md) | [31](part09-language-models/chapter31/README.md) |
| 31 | [31 预训练](part09-language-models/chapter31/README.md) | [11 Transformer](part03-sequences-attention/chapter11/README.md)、[30 语言模型的数据](part09-language-models/chapter30/README.md) | [34](part11-preference-verification/chapter34/README.md)、[37](part12-compression-inference/chapter37/README.md) |
| 32 | [32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md) | [5 计算](part01-foundations/chapter05/README.md)、[14 计算性能](part04-training-performance/chapter14/README.md)、[15 深度学习工具](part04-training-performance/chapter15/README.md) | [33](part10-hardware-parallel/chapter33/README.md)、[38](part12-compression-inference/chapter38/README.md)、[39](part12-compression-inference/chapter39/README.md) |
| 33 | [33 超越单节点的并行](part10-hardware-parallel/chapter33/README.md) | [14 计算性能](part04-training-performance/chapter14/README.md)、[32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md) | — |
| 34 | [34 微调](part11-preference-verification/chapter34/README.md) | [28 使用预训练语言模型](part09-language-models/chapter28/README.md)、[31 预训练](part09-language-models/chapter31/README.md) | [35](part11-preference-verification/chapter35/README.md)、[36](part11-preference-verification/chapter36/README.md)、[37](part12-compression-inference/chapter37/README.md)、[41](part13-agents-reasoning/chapter41/README.md)、[49](part14-representation-transfer/chapter49/README.md)、[51](part14-representation-transfer/chapter51/README.md)、[86](part21-privacy-fairness/chapter86/README.md) |
| 35 | [35 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | [26 强化学习](part08-reinforcement-control/chapter26/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | — |
| 36 | [36 蒸馏与推理](part11-preference-verification/chapter36/README.md) | [34 微调](part11-preference-verification/chapter34/README.md)、[37 模型压缩](part12-compression-inference/chapter37/README.md) | — |
| 37 | [37 模型压缩](part12-compression-inference/chapter37/README.md) | [31 预训练](part09-language-models/chapter31/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | [36](part11-preference-verification/chapter36/README.md)、[38](part12-compression-inference/chapter38/README.md) |
| 38 | [38 高效推理](part12-compression-inference/chapter38/README.md) | [32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md)、[37 模型压缩](part12-compression-inference/chapter37/README.md) | [39](part12-compression-inference/chapter39/README.md) |
| 39 | [39 推理服务系统](part12-compression-inference/chapter39/README.md) | [32 训练与推理硬件](part10-hardware-parallel/chapter32/README.md)、[38 高效推理](part12-compression-inference/chapter38/README.md) | — |
| 40 | [40 进阶架构](part12-compression-inference/chapter40/README.md) | [11 Transformer](part03-sequences-attention/chapter11/README.md)、[12 状态空间模型](part03-sequences-attention/chapter12/README.md)、[28 使用预训练语言模型](part09-language-models/chapter28/README.md) | — |
| 41 | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | [28 使用预训练语言模型](part09-language-models/chapter28/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | [42](part13-agents-reasoning/chapter42/README.md)、[43](part13-agents-reasoning/chapter43/README.md)、[44](part13-agents-reasoning/chapter44/README.md)、[45](part13-agents-reasoning/chapter45/README.md)、[46](part13-agents-reasoning/chapter46/README.md)、[77](part19-world-models-embodied/chapter77/README.md)、[78](part19-world-models-embodied/chapter78/README.md)、[79](part19-world-models-embodied/chapter79/README.md) |
| 42 | [42 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md) | [29 编码器、嵌入与检索](part09-language-models/chapter29/README.md)、[41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | — |
| 43 | [43 多智能体协作](part13-agents-reasoning/chapter43/README.md) | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | [44](part13-agents-reasoning/chapter44/README.md)、[45](part13-agents-reasoning/chapter45/README.md) |
| 44 | [44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[43 多智能体协作](part13-agents-reasoning/chapter43/README.md) | [45](part13-agents-reasoning/chapter45/README.md)、[46](part13-agents-reasoning/chapter46/README.md) |
| 45 | [45 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md) | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[43 多智能体协作](part13-agents-reasoning/chapter43/README.md)、[44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | [87](part21-privacy-fairness/chapter87/README.md) |
| 46 | [46 数学推理、形式验证与算法发现](part13-agents-reasoning/chapter46/README.md) | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[44 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | — |
| 47 | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[6 卷积神经网络](part02-vision/chapter06/README.md) | [48](part14-representation-transfer/chapter48/README.md)、[49](part14-representation-transfer/chapter49/README.md)、[61](part16-dynamics-generation/chapter61/README.md)、[62](part16-dynamics-generation/chapter62/README.md)、[63](part16-dynamics-generation/chapter63/README.md)、[64](part16-dynamics-generation/chapter64/README.md)、[76](part19-world-models-embodied/chapter76/README.md) |
| 48 | [48 自监督预训练与半监督学习](part14-representation-transfer/chapter48/README.md) | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | — |
| 49 | [49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | [50](part14-representation-transfer/chapter50/README.md)、[51](part14-representation-transfer/chapter51/README.md)、[71](part17-multimodal/chapter71/README.md) |
| 50 | [50 多任务、少样本与元学习](part14-representation-transfer/chapter50/README.md) | [49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | — |
| 51 | [51 持续学习、能力保持与数据遗忘](part14-representation-transfer/chapter51/README.md) | [49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | [87](part21-privacy-fairness/chapter87/README.md) |
| 52 | [52 神经机器翻译与多语学习](part14-representation-transfer/chapter52/README.md) | [10 注意力](part03-sequences-attention/chapter10/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md)、[29 编码器、嵌入与检索](part09-language-models/chapter29/README.md) | — |
| 53 | [53 结构化预测与信息抽取](part14-representation-transfer/chapter53/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md)、[29 编码器、嵌入与检索](part09-language-models/chapter29/README.md) | — |
| 54 | [54 图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[10 注意力](part03-sequences-attention/chapter10/README.md) | [55](part15-graph-recommendation/chapter55/README.md)、[56](part15-graph-recommendation/chapter56/README.md)、[82](part20-science/chapter82/README.md) |
| 55 | [55 几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md) | [6 卷积神经网络](part02-vision/chapter06/README.md)、[54 图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md) | [82](part20-science/chapter82/README.md)、[83](part20-science/chapter83/README.md) |
| 56 | [56 推荐系统](part15-graph-recommendation/chapter56/README.md) | [3 线性分类](part01-foundations/chapter03/README.md)、[54 图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md) | [57](part15-graph-recommendation/chapter57/README.md) |
| 57 | [57 现代推荐、排序与生成式检索](part15-graph-recommendation/chapter57/README.md) | [56 推荐系统](part15-graph-recommendation/chapter56/README.md)、[29 编码器、嵌入与检索](part09-language-models/chapter29/README.md) | — |
| 58 | [58 表格数据、不平衡分类与稀有事件](part15-graph-recommendation/chapter58/README.md) | [3 线性分类](part01-foundations/chapter03/README.md)、[4 多层感知机](part01-foundations/chapter04/README.md) | — |
| 59 | [59 时间序列预测、插补与异常检测](part15-graph-recommendation/chapter59/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | — |
| 60 | [60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | [17 线性代数](part05-optimization-math/chapter17/README.md)、[18 微积分与自动微分](part05-optimization-math/chapter18/README.md)、[20 概率与统计学习](part06-probability-statistics/chapter20/README.md) | [61](part16-dynamics-generation/chapter61/README.md)、[64](part16-dynamics-generation/chapter64/README.md)、[76](part19-world-models-embodied/chapter76/README.md)、[81](part20-science/chapter81/README.md) |
| 61 | [61 隐变量生成模型、可逆流与能量模型](part16-dynamics-generation/chapter61/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md)、[60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | [63](part16-dynamics-generation/chapter63/README.md) |
| 62 | [62 联想记忆、玻尔兹曼机与深度信念网络](part16-dynamics-generation/chapter62/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | — |
| 63 | [63 生成对抗网络](part16-dynamics-generation/chapter63/README.md) | [47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md)、[61 隐变量生成模型、可逆流与能量模型](part16-dynamics-generation/chapter61/README.md) | [64](part16-dynamics-generation/chapter64/README.md) |
| 64 | [64 扩散模型](part16-dynamics-generation/chapter64/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md)、[60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md)、[63 生成对抗网络](part16-dynamics-generation/chapter63/README.md) | [65](part16-dynamics-generation/chapter65/README.md)、[66](part16-dynamics-generation/chapter66/README.md)、[69](part17-multimodal/chapter69/README.md)、[72](part17-multimodal/chapter72/README.md)、[85](part20-science/chapter85/README.md) |
| 65 | [65 图像与声音的自回归生成](part16-dynamics-generation/chapter65/README.md) | [28 使用预训练语言模型](part09-language-models/chapter28/README.md)、[64 扩散模型](part16-dynamics-generation/chapter64/README.md)、[70 语音识别、音频表示与合成](part17-multimodal/chapter70/README.md) | [66](part16-dynamics-generation/chapter66/README.md) |
| 66 | [66 自回归扩散与分块生成](part16-dynamics-generation/chapter66/README.md) | [64 扩散模型](part16-dynamics-generation/chapter64/README.md)、[65 图像与声音的自回归生成](part16-dynamics-generation/chapter65/README.md) | — |
| 67 | [67 现代目标检测与可提示分割](part17-multimodal/chapter67/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md)、[8 计算机视觉](part02-vision/chapter08/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md) | — |
| 68 | [68 三维视觉与神经渲染](part17-multimodal/chapter68/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md)、[8 计算机视觉](part02-vision/chapter08/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md) | — |
| 69 | [69 视频理解与视频生成](part17-multimodal/chapter69/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md)、[8 计算机视觉](part02-vision/chapter08/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md)、[64 扩散模型](part16-dynamics-generation/chapter64/README.md) | [78](part19-world-models-embodied/chapter78/README.md) |
| 70 | [70 语音识别、音频表示与合成](part17-multimodal/chapter70/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md)、[9 序列模型](part03-sequences-attention/chapter09/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md) | [65](part16-dynamics-generation/chapter65/README.md)、[72](part17-multimodal/chapter72/README.md) |
| 71 | [71 视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md) | [11 Transformer](part03-sequences-attention/chapter11/README.md)、[29 编码器、嵌入与检索](part09-language-models/chapter29/README.md)、[49 迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | [72](part17-multimodal/chapter72/README.md)、[79](part19-world-models-embodied/chapter79/README.md) |
| 72 | [72 多模态融合、生成与交互](part17-multimodal/chapter72/README.md) | [64 扩散模型](part16-dynamics-generation/chapter64/README.md)、[70 语音识别、音频表示与合成](part17-multimodal/chapter70/README.md)、[71 视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md) | — |
| 73 | [73 可解释性、特征归因与机制分析](part18-interpretability-failure/chapter73/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[7 现代卷积神经网络](part02-vision/chapter07/README.md)、[11 Transformer](part03-sequences-attention/chapter11/README.md) | [75](part18-interpretability-failure/chapter75/README.md) |
| 74 | [74 因果推断与因果表示学习](part18-interpretability-failure/chapter74/README.md) | [20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md) | — |
| 75 | [75 对抗鲁棒性与模型失效分析](part18-interpretability-failure/chapter75/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[7 现代卷积神经网络](part02-vision/chapter07/README.md)、[73 可解释性、特征归因与机制分析](part18-interpretability-failure/chapter73/README.md) | — |
| 76 | [76 世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md) | [26 强化学习](part08-reinforcement-control/chapter26/README.md)、[27 深度强化学习](part08-reinforcement-control/chapter27/README.md)、[47 自编码器与表示学习](part14-representation-transfer/chapter47/README.md)、[60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | [77](part19-world-models-embodied/chapter77/README.md)、[78](part19-world-models-embodied/chapter78/README.md) |
| 77 | [77 世界模型（二）想象、搜索与长程决策](part19-world-models-embodied/chapter77/README.md) | [26 强化学习](part08-reinforcement-control/chapter26/README.md)、[27 深度强化学习](part08-reinforcement-control/chapter27/README.md)、[41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[76 世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md) | [78](part19-world-models-embodied/chapter78/README.md) |
| 78 | [78 世界模型（三）可交互视频与模拟环境](part19-world-models-embodied/chapter78/README.md) | [41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[69 视频理解与视频生成](part17-multimodal/chapter69/README.md)、[76 世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md)、[77 世界模型（二）想象、搜索与长程决策](part19-world-models-embodied/chapter77/README.md) | [79](part19-world-models-embodied/chapter79/README.md) |
| 79 | [79 具身智能与视觉语言动作模型](part19-world-models-embodied/chapter79/README.md) | [27 深度强化学习](part08-reinforcement-control/chapter27/README.md)、[41 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)、[71 视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md)、[78 世界模型（三）可交互视频与模拟环境](part19-world-models-embodied/chapter78/README.md) | — |
| 80 | [80 从 AlphaGo 到隐藏信息博弈](part19-world-models-embodied/chapter80/README.md) | [26 强化学习](part08-reinforcement-control/chapter26/README.md)、[27 深度强化学习](part08-reinforcement-control/chapter27/README.md) | — |
| 81 | [81 科学机器学习与神经算子](part20-science/chapter81/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[18 微积分与自动微分](part05-optimization-math/chapter18/README.md)、[20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[60 动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | [84](part20-science/chapter84/README.md)、[85](part20-science/chapter85/README.md) |
| 82 | [82 分子与材料的几何表示学习](part20-science/chapter82/README.md) | [17 线性代数](part05-optimization-math/chapter17/README.md)、[54 图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md)、[55 几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md) | [83](part20-science/chapter83/README.md) |
| 83 | [83 AlphaFold 与蛋白质结构预测](part20-science/chapter83/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[7 现代卷积神经网络](part02-vision/chapter07/README.md)、[55 几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md)、[82 分子与材料的几何表示学习](part20-science/chapter82/README.md) | — |
| 84 | [84 全球天气预报与地球系统建模](part20-science/chapter84/README.md) | [9 序列模型](part03-sequences-attention/chapter09/README.md)、[81 科学机器学习与神经算子](part20-science/chapter81/README.md) | — |
| 85 | [85 成像逆问题与学习重建](part20-science/chapter85/README.md) | [7 现代卷积神经网络](part02-vision/chapter07/README.md)、[64 扩散模型](part16-dynamics-generation/chapter64/README.md)、[81 科学机器学习与神经算子](part20-science/chapter81/README.md) | — |
| 86 | [86 隐私、联邦学习与群体公平](part21-privacy-fairness/chapter86/README.md) | [4 多层感知机](part01-foundations/chapter04/README.md)、[20 概率与统计学习](part06-probability-statistics/chapter20/README.md)、[25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md)、[34 微调](part11-preference-verification/chapter34/README.md) | [87](part21-privacy-fairness/chapter87/README.md) |
| 87 | [87 从数据质量到上线后的模型维护](part21-privacy-fairness/chapter87/README.md) | [25 预测不确定性与风险决策](part07-structured-inference/chapter25/README.md)、[45 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md)、[51 持续学习、能力保持与数据遗忘](part14-representation-transfer/chapter51/README.md)、[86 隐私、联邦学习与群体公平](part21-privacy-fairness/chapter86/README.md) | — |

## 关键先修链

1. **数学主干**：第 1 章 → 第 17 章（线性代数）→ 第 18 章（微积分与自动微分）→ 第 19 章（优化）→ 第 20 章（概率统计）→ 第 21 章（信息论）。
2. **深度学习主干**：第 2–4 章 → 第 5 章 → 第 6–7 章 → 第 9–10 章 → 第 11 章（Transformer）→ 第 12、40 章（进阶架构）。
3. **大模型主干**：第 11 章 → 第 30 章（数据）→ 第 31 章（预训练）→ 第 34 章（微调）→ 第 35 章（偏好优化）→ 第 36–39 章（压缩、推理、服务）→ 第 41–45 章（智能体）。
4. **生成主线**：第 47 章 → 第 60 章（动力学/流）→ 第 61 章（隐变量模型）→ 第 63 章（GAN）→ 第 64–66 章（扩散/自回归生成）。
5. **决策主线**：第 26 章 → 第 27 章 → 第 35 章 → 第 76–80 章（世界模型、具身智能、博弈）。

> 机器可读数据：[references/knowledge-graph.json](https://github.com/SIITW/d2l-extended/blob/main/references/knowledge-graph.json)
