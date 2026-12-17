# notebooks/ — 配套 Jupyter Notebook

本目录提供全书 **21 篇 · 87 章** 的逐章 Notebook：每章一个 `.ipynb`，由
`scripts/build_notebooks.py` 从 `docs/` 下的 Markdown 正文自动提取标题与 Python 代码块生成。

- **覆盖范围**：全部 87 章（每章一个 Notebook），共 **87** 个 Notebook、**5131** 个代码单元。
- **内容**：每个 Notebook 顶部给出处、许可与运行状态；随后按正文单元给出小节标题与 python 代码块。
- **运行状态：未执行（not executed）**。代码取自教材正文，需要 PyTorch 与本书配套的 `d2l` 包，
  以及相应章节的数据集/GPU；本仓库不附带运行输出。代码块中形如 `d2l.*` 的接口与数据集下载
  需按正文相应节的说明准备环境。
- **静态检查**：生成时对每个代码单元调用 `ast.parse` 做语法检查，共 **958** 个单元存在语法告警/错误
  （例如省略号片段、伪代码或片段上下文）；这些单元保持教材原样，不擅自改写。
- **生成方式**（在仓库根目录执行）：

  ~~~bash
  python3 scripts/build_notebooks.py
  python3 scripts/check_notebooks.py   # 结构/字段/语法复核，不执行代码
  ~~~

  Notebook 是生成产物：**不要手工编辑**；若要修改代码，请改正文来源（本书的唯一正文来源是
  不随仓库分发的 LaTeX 工程，经转换脚本生成 `docs/`）。

- **机器可读索引**：[index.json](index.json)。

## 章节索引

| 篇 | 章 | Notebook | 代码单元 | Markdown 单元 | 语法告警 |
|---|---|---|---:|---:|---:|
| 第 1 篇　从数据到神经网络 | 第 1 章　预备知识 | [part01-foundations/chapter01.ipynb](part01-foundations/chapter01.ipynb) | 124 | 110 | 2 |
| 第 1 篇　从数据到神经网络 | 第 2 章　线性回归 | [part01-foundations/chapter02.ipynb](part01-foundations/chapter02.ipynb) | 94 | 108 | 0 |
| 第 1 篇　从数据到神经网络 | 第 3 章　线性分类 | [part01-foundations/chapter03.ipynb](part01-foundations/chapter03.ipynb) | 78 | 206 | 7 |
| 第 1 篇　从数据到神经网络 | 第 4 章　多层感知机 | [part01-foundations/chapter04.ipynb](part01-foundations/chapter04.ipynb) | 79 | 209 | 15 |
| 第 1 篇　从数据到神经网络 | 第 5 章　计算 | [part01-foundations/chapter05.ipynb](part01-foundations/chapter05.ipynb) | 170 | 142 | 4 |
| 第 2 篇　从像素到物体 | 第 6 章　卷积神经网络 | [part02-vision/chapter06.ipynb](part02-vision/chapter06.ipynb) | 52 | 95 | 1 |
| 第 2 篇　从像素到物体 | 第 7 章　现代卷积神经网络 | [part02-vision/chapter07.ipynb](part02-vision/chapter07.ipynb) | 127 | 128 | 21 |
| 第 2 篇　从像素到物体 | 第 8 章　计算机视觉 | [part02-vision/chapter08.ipynb](part02-vision/chapter08.ipynb) | 207 | 149 | 24 |
| 第 3 篇　序列、注意力与状态 | 第 9 章　序列模型 | [part03-sequences-attention/chapter09.ipynb](part03-sequences-attention/chapter09.ipynb) | 146 | 207 | 24 |
| 第 3 篇　序列、注意力与状态 | 第 10 章　注意力 | [part03-sequences-attention/chapter10.ipynb](part03-sequences-attention/chapter10.ipynb) | 105 | 244 | 0 |
| 第 3 篇　序列、注意力与状态 | 第 11 章　Transformer | [part03-sequences-attention/chapter11.ipynb](part03-sequences-attention/chapter11.ipynb) | 152 | 390 | 64 |
| 第 3 篇　序列、注意力与状态 | 第 12 章　状态空间模型 | [part03-sequences-attention/chapter12.ipynb](part03-sequences-attention/chapter12.ipynb) | 190 | 283 | 20 |
| 第 4 篇　训练算法与计算性能 | 第 13 章　优化算法 | [part04-training-performance/chapter13.ipynb](part04-training-performance/chapter13.ipynb) | 152 | 244 | 43 |
| 第 4 篇　训练算法与计算性能 | 第 14 章　计算性能 | [part04-training-performance/chapter14.ipynb](part04-training-performance/chapter14.ipynb) | 113 | 139 | 69 |
| 第 4 篇　训练算法与计算性能 | 第 15 章　深度学习工具 | [part04-training-performance/chapter15.ipynb](part04-training-performance/chapter15.ipynb) | 27 | 96 | 9 |
| 第 4 篇　训练算法与计算性能 | 第 16 章　超参数优化 | [part04-training-performance/chapter16.ipynb](part04-training-performance/chapter16.ipynb) | 62 | 88 | 2 |
| 第 5 篇　从线性代数到优化理论 | 第 17 章　线性代数 | [part05-optimization-math/chapter17.ipynb](part05-optimization-math/chapter17.ipynb) | 58 | 108 | 5 |
| 第 5 篇　从线性代数到优化理论 | 第 18 章　微积分与自动微分 | [part05-optimization-math/chapter18.ipynb](part05-optimization-math/chapter18.ipynb) | 52 | 131 | 7 |
| 第 5 篇　从线性代数到优化理论 | 第 19 章　优化 | [part05-optimization-math/chapter19.ipynb](part05-optimization-math/chapter19.ipynb) | 95 | 278 | 12 |
| 第 6 篇　概率、信息与统计学习 | 第 20 章　概率与统计学习 | [part06-probability-statistics/chapter20.ipynb](part06-probability-statistics/chapter20.ipynb) | 105 | 244 | 11 |
| 第 6 篇　概率、信息与统计学习 | 第 21 章　信息论与散度 | [part06-probability-statistics/chapter21.ipynb](part06-probability-statistics/chapter21.ipynb) | 83 | 244 | 11 |
| 第 6 篇　概率、信息与统计学习 | 第 22 章　深度网络的表达、优化与泛化 | [part06-probability-statistics/chapter22.ipynb](part06-probability-statistics/chapter22.ipynb) | 5 | 106 | 0 |
| 第 7 篇　结构化推断与不确定性 | 第 23 章　概率图模型与结构化推断 | [part07-structured-inference/chapter23.ipynb](part07-structured-inference/chapter23.ipynb) | 11 | 108 | 0 |
| 第 7 篇　结构化推断与不确定性 | 第 24 章　高斯过程 | [part07-structured-inference/chapter24.ipynb](part07-structured-inference/chapter24.ipynb) | 40 | 91 | 3 |
| 第 7 篇　结构化推断与不确定性 | 第 25 章　预测不确定性与风险决策 | [part07-structured-inference/chapter25.ipynb](part07-structured-inference/chapter25.ipynb) | 12 | 108 | 0 |
| 第 8 篇　强化学习与控制 | 第 26 章　强化学习 | [part08-reinforcement-control/chapter26.ipynb](part08-reinforcement-control/chapter26.ipynb) | 144 | 175 | 37 |
| 第 8 篇　强化学习与控制 | 第 27 章　深度强化学习 | [part08-reinforcement-control/chapter27.ipynb](part08-reinforcement-control/chapter27.ipynb) | 156 | 161 | 28 |
| 第 9 篇　从使用语言模型到预训练 | 第 28 章　使用预训练语言模型 | [part09-language-models/chapter28.ipynb](part09-language-models/chapter28.ipynb) | 402 | 177 | 153 |
| 第 9 篇　从使用语言模型到预训练 | 第 29 章　编码器、嵌入与检索 | [part09-language-models/chapter29.ipynb](part09-language-models/chapter29.ipynb) | 273 | 244 | 131 |
| 第 9 篇　从使用语言模型到预训练 | 第 30 章　语言模型的数据 | [part09-language-models/chapter30.ipynb](part09-language-models/chapter30.ipynb) | 294 | 109 | 152 |
| 第 9 篇　从使用语言模型到预训练 | 第 31 章　预训练 | [part09-language-models/chapter31.ipynb](part09-language-models/chapter31.ipynb) | 163 | 159 | 2 |
| 第 10 篇　训练硬件与分布式并行 | 第 32 章　训练与推理硬件 | [part10-hardware-parallel/chapter32.ipynb](part10-hardware-parallel/chapter32.ipynb) | 159 | 149 | 0 |
| 第 10 篇　训练硬件与分布式并行 | 第 33 章　超越单节点的并行 | [part10-hardware-parallel/chapter33.ipynb](part10-hardware-parallel/chapter33.ipynb) | 24 | 132 | 2 |
| 第 11 篇　从示范、偏好与验证中学习 | 第 34 章　微调 | [part11-preference-verification/chapter34.ipynb](part11-preference-verification/chapter34.ipynb) | 26 | 119 | 1 |
| 第 11 篇　从示范、偏好与验证中学习 | 第 35 章　偏好优化与强化学习 | [part11-preference-verification/chapter35.ipynb](part11-preference-verification/chapter35.ipynb) | 23 | 126 | 0 |
| 第 11 篇　从示范、偏好与验证中学习 | 第 36 章　蒸馏与推理 | [part11-preference-verification/chapter36.ipynb](part11-preference-verification/chapter36.ipynb) | 17 | 104 | 0 |
| 第 12 篇　压缩、推理与架构权衡 | 第 37 章　模型压缩 | [part12-compression-inference/chapter37.ipynb](part12-compression-inference/chapter37.ipynb) | 20 | 104 | 0 |
| 第 12 篇　压缩、推理与架构权衡 | 第 38 章　高效推理 | [part12-compression-inference/chapter38.ipynb](part12-compression-inference/chapter38.ipynb) | 31 | 106 | 0 |
| 第 12 篇　压缩、推理与架构权衡 | 第 39 章　推理服务系统 | [part12-compression-inference/chapter39.ipynb](part12-compression-inference/chapter39.ipynb) | 24 | 122 | 0 |
| 第 12 篇　压缩、推理与架构权衡 | 第 40 章　进阶架构 | [part12-compression-inference/chapter40.ipynb](part12-compression-inference/chapter40.ipynb) | 21 | 120 | 0 |
| 第 13 篇　智能体与可验证推理 | 第 41 章　智能体与工具使用 | [part13-agents-reasoning/chapter41.ipynb](part13-agents-reasoning/chapter41.ipynb) | 17 | 104 | 0 |
| 第 13 篇　智能体与可验证推理 | 第 42 章　检索、上下文与长期记忆 | [part13-agents-reasoning/chapter42.ipynb](part13-agents-reasoning/chapter42.ipynb) | 31 | 183 | 0 |
| 第 13 篇　智能体与可验证推理 | 第 43 章　多智能体协作 | [part13-agents-reasoning/chapter43.ipynb](part13-agents-reasoning/chapter43.ipynb) | 19 | 104 | 1 |
| 第 13 篇　智能体与可验证推理 | 第 44 章　智能体的搜索与自改进 | [part13-agents-reasoning/chapter44.ipynb](part13-agents-reasoning/chapter44.ipynb) | 20 | 117 | 1 |
| 第 13 篇　智能体与可验证推理 | 第 45 章　智能体的评估与安全 | [part13-agents-reasoning/chapter45.ipynb](part13-agents-reasoning/chapter45.ipynb) | 13 | 113 | 0 |
| 第 13 篇　智能体与可验证推理 | 第 46 章　数学推理、形式验证与算法发现 | [part13-agents-reasoning/chapter46.ipynb](part13-agents-reasoning/chapter46.ipynb) | 12 | 109 | 4 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 47 章　自编码器与表示学习 | [part14-representation-transfer/chapter47.ipynb](part14-representation-transfer/chapter47.ipynb) | 12 | 102 | 0 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 48 章　自监督预训练与半监督学习 | [part14-representation-transfer/chapter48.ipynb](part14-representation-transfer/chapter48.ipynb) | 14 | 98 | 0 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 49 章　迁移学习、领域自适应与领域泛化 | [part14-representation-transfer/chapter49.ipynb](part14-representation-transfer/chapter49.ipynb) | 14 | 92 | 0 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 50 章　多任务、少样本与元学习 | [part14-representation-transfer/chapter50.ipynb](part14-representation-transfer/chapter50.ipynb) | 12 | 97 | 0 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 51 章　持续学习、能力保持与数据遗忘 | [part14-representation-transfer/chapter51.ipynb](part14-representation-transfer/chapter51.ipynb) | 11 | 97 | 1 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 52 章　神经机器翻译与多语学习 | [part14-representation-transfer/chapter52.ipynb](part14-representation-transfer/chapter52.ipynb) | 9 | 107 | 1 |
| 第 14 篇　表示学习、迁移与语言应用 | 第 53 章　结构化预测与信息抽取 | [part14-representation-transfer/chapter53.ipynb](part14-representation-transfer/chapter53.ipynb) | 27 | 144 | 0 |
| 第 15 篇　图、推荐与结构化数据 | 第 54 章　图神经网络与关系学习 | [part15-graph-recommendation/chapter54.ipynb](part15-graph-recommendation/chapter54.ipynb) | 13 | 118 | 0 |
| 第 15 篇　图、推荐与结构化数据 | 第 55 章　几何深度学习与等变网络 | [part15-graph-recommendation/chapter55.ipynb](part15-graph-recommendation/chapter55.ipynb) | 10 | 106 | 0 |
| 第 15 篇　图、推荐与结构化数据 | 第 56 章　推荐系统 | [part15-graph-recommendation/chapter56.ipynb](part15-graph-recommendation/chapter56.ipynb) | 68 | 136 | 14 |
| 第 15 篇　图、推荐与结构化数据 | 第 57 章　现代推荐、排序与生成式检索 | [part15-graph-recommendation/chapter57.ipynb](part15-graph-recommendation/chapter57.ipynb) | 13 | 110 | 0 |
| 第 15 篇　图、推荐与结构化数据 | 第 58 章　表格数据、不平衡分类与稀有事件 | [part15-graph-recommendation/chapter58.ipynb](part15-graph-recommendation/chapter58.ipynb) | 10 | 133 | 0 |
| 第 15 篇　图、推荐与结构化数据 | 第 59 章　时间序列预测、插补与异常检测 | [part15-graph-recommendation/chapter59.ipynb](part15-graph-recommendation/chapter59.ipynb) | 10 | 111 | 0 |
| 第 16 篇　连续动力学与生成机制 | 第 60 章　动力学：微分方程与生成流 | [part16-dynamics-generation/chapter60.ipynb](part16-dynamics-generation/chapter60.ipynb) | 71 | 151 | 10 |
| 第 16 篇　连续动力学与生成机制 | 第 61 章　隐变量生成模型、可逆流与能量模型 | [part16-dynamics-generation/chapter61.ipynb](part16-dynamics-generation/chapter61.ipynb) | 17 | 115 | 1 |
| 第 16 篇　连续动力学与生成机制 | 第 62 章　联想记忆、玻尔兹曼机与深度信念网络 | [part16-dynamics-generation/chapter62.ipynb](part16-dynamics-generation/chapter62.ipynb) | 8 | 123 | 0 |
| 第 16 篇　连续动力学与生成机制 | 第 63 章　生成对抗网络 | [part16-dynamics-generation/chapter63.ipynb](part16-dynamics-generation/chapter63.ipynb) | 137 | 211 | 25 |
| 第 16 篇　连续动力学与生成机制 | 第 64 章　扩散模型 | [part16-dynamics-generation/chapter64.ipynb](part16-dynamics-generation/chapter64.ipynb) | 198 | 371 | 36 |
| 第 16 篇　连续动力学与生成机制 | 第 65 章　图像与声音的自回归生成 | [part16-dynamics-generation/chapter65.ipynb](part16-dynamics-generation/chapter65.ipynb) | 12 | 113 | 0 |
| 第 16 篇　连续动力学与生成机制 | 第 66 章　自回归扩散与分块生成 | [part16-dynamics-generation/chapter66.ipynb](part16-dynamics-generation/chapter66.ipynb) | 18 | 127 | 0 |
| 第 17 篇　视觉、语音与多模态学习 | 第 67 章　现代目标检测与可提示分割 | [part17-multimodal/chapter67.ipynb](part17-multimodal/chapter67.ipynb) | 9 | 109 | 0 |
| 第 17 篇　视觉、语音与多模态学习 | 第 68 章　三维视觉与神经渲染 | [part17-multimodal/chapter68.ipynb](part17-multimodal/chapter68.ipynb) | 14 | 117 | 0 |
| 第 17 篇　视觉、语音与多模态学习 | 第 69 章　视频理解与视频生成 | [part17-multimodal/chapter69.ipynb](part17-multimodal/chapter69.ipynb) | 12 | 111 | 0 |
| 第 17 篇　视觉、语音与多模态学习 | 第 70 章　语音识别、音频表示与合成 | [part17-multimodal/chapter70.ipynb](part17-multimodal/chapter70.ipynb) | 12 | 105 | 0 |
| 第 17 篇　视觉、语音与多模态学习 | 第 71 章　视觉语言模型与跨模态对齐 | [part17-multimodal/chapter71.ipynb](part17-multimodal/chapter71.ipynb) | 9 | 121 | 1 |
| 第 17 篇　视觉、语音与多模态学习 | 第 72 章　多模态融合、生成与交互 | [part17-multimodal/chapter72.ipynb](part17-multimodal/chapter72.ipynb) | 9 | 119 | 0 |
| 第 18 篇　解释、干预与模型失效 | 第 73 章　可解释性、特征归因与机制分析 | [part18-interpretability-failure/chapter73.ipynb](part18-interpretability-failure/chapter73.ipynb) | 7 | 98 | 0 |
| 第 18 篇　解释、干预与模型失效 | 第 74 章　因果推断与因果表示学习 | [part18-interpretability-failure/chapter74.ipynb](part18-interpretability-failure/chapter74.ipynb) | 8 | 104 | 0 |
| 第 18 篇　解释、干预与模型失效 | 第 75 章　对抗鲁棒性与模型失效分析 | [part18-interpretability-failure/chapter75.ipynb](part18-interpretability-failure/chapter75.ipynb) | 9 | 118 | 0 |
| 第 19 篇　世界模型、博弈与具身智能 | 第 76 章　世界模型（一）从观测学习潜在动力学 | [part19-world-models-embodied/chapter76.ipynb](part19-world-models-embodied/chapter76.ipynb) | 20 | 114 | 0 |
| 第 19 篇　世界模型、博弈与具身智能 | 第 77 章　世界模型（二）想象、搜索与长程决策 | [part19-world-models-embodied/chapter77.ipynb](part19-world-models-embodied/chapter77.ipynb) | 6 | 92 | 0 |
| 第 19 篇　世界模型、博弈与具身智能 | 第 78 章　世界模型（三）可交互视频与模拟环境 | [part19-world-models-embodied/chapter78.ipynb](part19-world-models-embodied/chapter78.ipynb) | 11 | 93 | 0 |
| 第 19 篇　世界模型、博弈与具身智能 | 第 79 章　具身智能与视觉语言动作模型 | [part19-world-models-embodied/chapter79.ipynb](part19-world-models-embodied/chapter79.ipynb) | 9 | 94 | 0 |
| 第 19 篇　世界模型、博弈与具身智能 | 第 80 章　从 AlphaGo 到隐藏信息博弈 | [part19-world-models-embodied/chapter80.ipynb](part19-world-models-embodied/chapter80.ipynb) | 7 | 119 | 0 |
| 第 20 篇　科学计算与结构预测 | 第 81 章　科学机器学习与神经算子 | [part20-science/chapter81.ipynb](part20-science/chapter81.ipynb) | 11 | 130 | 1 |
| 第 20 篇　科学计算与结构预测 | 第 82 章　分子与材料的几何表示学习 | [part20-science/chapter82.ipynb](part20-science/chapter82.ipynb) | 10 | 115 | 0 |
| 第 20 篇　科学计算与结构预测 | 第 83 章　AlphaFold 与蛋白质结构预测 | [part20-science/chapter83.ipynb](part20-science/chapter83.ipynb) | 15 | 126 | 0 |
| 第 20 篇　科学计算与结构预测 | 第 84 章　全球天气预报与地球系统建模 | [part20-science/chapter84.ipynb](part20-science/chapter84.ipynb) | 12 | 108 | 2 |
| 第 20 篇　科学计算与结构预测 | 第 85 章　成像逆问题与学习重建 | [part20-science/chapter85.ipynb](part20-science/chapter85.ipynb) | 11 | 118 | 0 |
| 第 21 篇　隐私、公平与上线维护 | 第 86 章　隐私、联邦学习与群体公平 | [part21-privacy-fairness/chapter86.ipynb](part21-privacy-fairness/chapter86.ipynb) | 7 | 96 | 0 |
| 第 21 篇　隐私、公平与上线维护 | 第 87 章　从数据质量到上线后的模型维护 | [part21-privacy-fairness/chapter87.ipynb](part21-privacy-fairness/chapter87.ipynb) | 11 | 104 | 0 |
