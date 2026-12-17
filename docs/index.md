# 《动手学深度学习：拓展与前沿》文档入口

> **非官方中文增订版**（Dive into Deep Learning: Extended Edition）· v1.0.0

![《动手学深度学习：拓展与前沿》横向封面 Banner](../assets/banner/banner.png)

本目录（`docs/`）是全书 **87 章** 的 GitHub 在线阅读版。每章拆为一个章首页（`README.md`）与若干单元文件，公式使用 MathJax，TikZ 架构图为 SVG 矢量图，原书插图为 WebP，交叉引用与参考文献均可点击，习题解答收进可折叠区块。

> **覆盖范围**：本在线版与 `docs/` 仅覆盖 **87 章正文**；PDF 的卷首（版本与编写说明、课程版使用说明）、安装、符号表、导论，以及后置附录与索引（约第 8,683–9,203 页）不在在线版内。

## 文档导航

- [完整目录（21 篇 / 87 章 / 807 节）](contents.md) — 按阅读顺序列出全部篇、章与单元。
- [在线阅读站点（MkDocs Material）](https://siitw.github.io/d2l-extended/) — 全文搜索、深浅色模式与章节连续翻页。
- [按研究方向划分的学习路线](learning-paths.md) — 7 条路线：大模型全栈、视觉与多模态、强化学习与世界模型、大模型系统、数学理论、科学智能、可信与上线维护。
- [知识图谱与先修关系](knowledge-graph.md) — 87 章先修/后继表与 Mermaid 关系图。
- [模型架构图索引](architecture-index.md) — 从 TikZ 图题注抽取的架构/结构/流程图片索引。
- [经典论文与章节对应表](classic-papers.md) — 613 篇（项）经典论文与 87 章的对应表。
- [数学公式速查](math-cheatsheet.md) — 线性代数、微积分、优化、概率、信息论与深度学习核心公式。
- [章节独立下载](downloads.md) — 在线按章阅读、Markdown 下载、按章 ZIP 打包与 Releases 说明。
- [社区勘误与版本记录](errata.md) — 如何提交勘误、处理流程、已知转换遗留与版本记录。
- [参考文献](references.md) — 全书引用的文献条目，可点击定位。
- [配套 Notebook](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md) — 87 章 Jupyter Notebook（自动生成、未执行，含已知限制）。
- [项目首页](../README.md) — 关于本书、本书特色、内容规模、发布物、署名与许可。

## 配套资源与站点

- **配套 Notebook**：`notebooks/`，87 章各一个 `.ipynb`（共 5131 个代码单元、12066 个 Markdown 单元），由中文正文代码块自动抽取，**尚未运行**；部分单元为依赖上下文的片段。索引与说明：[notebooks/README.md](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md)。
- **学习与查阅页面**：学习路线、知识图谱、架构图索引、经典论文对应表、数学公式速查、章节独立下载、社区勘误（见上方文档导航）；机器可读数据位于 `references/*.json`。
- **章节独立下载**：`scripts/export_chapter.py` 可按章打包 Markdown 与引用资源为 ZIP（输出到 `dist/chapters/`，不纳入 Git）。

## 章节目录

按篇与成书章号顺序排列（与 PDF 目录及 LaTeX CourseStart 映射一致）。

| 章 | 标题 | 单元 |
|---:|---|---|
| 1 | [预备知识](part01-foundations/chapter01/README.md) | 1.1、1.2、1.3、1.4、1.5、1.6、1.A |
| 2 | [线性回归](part01-foundations/chapter02/README.md) | 2.1、2.2、2.3、2.4、2.5、2.6、2.7、2.A |
| 3 | [线性分类](part01-foundations/chapter03/README.md) | 3.1、3.2、3.3、3.4、3A、3A.1、3A.2、3A.3、3A.4、3A.5、3A.6、3A.7、3A.8、3A.9、拓展阅读文献、3.5、3.6、3.A |
| 4 | [多层感知机](part01-foundations/chapter04/README.md) | 4.1、4.2、4.3、4.4、4A、4A.1、4A.2、4A.3、4A.4、4A.5、4A.6、4A.7、4A.8、4A.9、拓展阅读文献、4.5、4.6、4.7、4.A |
| 5 | [计算](part01-foundations/chapter05/README.md) | 5.A、5.1、5.2、5.3、5.4、5.5、5.6、5.7、5.8、5.B |
| 6 | [卷积神经网络](part02-vision/chapter06/README.md) | 6.A、6.1、6.2、6.3、6.4、6.5、6.6、6.B |
| 7 | [现代卷积神经网络](part02-vision/chapter07/README.md) | 7.1、7.2、7.3、7.4、7.5、7.6、7.7、7.8、7.A |
| 8 | [计算机视觉](part02-vision/chapter08/README.md) | 8.1、8.2、8.3、8.4、8.5、8.6、8.7、8.8、8.9、8.10、8.11、8.12、8.13、8.14、8.A |
| 9 | [序列模型](part03-sequences-attention/chapter09/README.md) | 9.1、9.2、9.3、9A、9A.1、9A.2、9A.3、9A.4、9A.5、9A.6、9A.7、9A.8、9A.9、拓展阅读文献、9.4、9.5、9.6、9.A |
| 10 | [注意力](part03-sequences-attention/chapter10/README.md) | 10.1、10.2、10.3、10.4、10A、10A.1、10A.2、10A.3、10A.4、10A.5、10A.6、10A.7、10A.8、10A.9、拓展阅读文献、10.5、10.6、10.7、10.8、10.A |
| 11 | [Transformer](part03-sequences-attention/chapter11/README.md) | 11.1、11.2、11.3、11.4、11.5、11.6、11A、11A.1、11A.2、11A.3、11A.4、11A.5、11A.6、11A.7、11A.8、11A.9、拓展阅读文献、11.7、11B、11B.1、11B.2、11B.3、11B.4、11B.5、11B.6、11B.7、11B.8、11B.9、拓展阅读文献、11.8、11.A |
| 12 | [状态空间模型](part03-sequences-attention/chapter12/README.md) | 12.1、12.2、12.3、12.4、12.5、12.6、12.7、12A、12A.1、12A.2、12A.3、12A.4、12A.5、12A.6、12A.7、12A.8、12A.9、拓展阅读文献、12.8、12.9、12.A |
| 13 | [优化算法](part04-training-performance/chapter13/README.md) | 13.1、13.2、13.3、13.4、13.5、13.6、13.7、13.8、13.9、13.10、13A、13A.1、13A.2、13A.3、13A.4、13A.5、13A.6、13A.7、13A.8、13A.9、拓展阅读文献、13.11、13.A |
| 14 | [计算性能](part04-training-performance/chapter14/README.md) | 14.1、14.2、14.3、14.4、14.5、14.6、14.7、14.8、14.9 |
| 15 | [深度学习工具](part04-training-performance/chapter15/README.md) | 15.A、15.1、15.2、15.3、15.4、15.5、15.6、15.7、15.8 |
| 16 | [超参数优化](part04-training-performance/chapter16/README.md) | 16.1、16.2、16.3、16.4、16.5、16.A |
| 17 | [线性代数](part05-optimization-math/chapter17/README.md) | 17.1、17.2、17.3、17.4、17.5、17.6 |
| 18 | [微积分与自动微分](part05-optimization-math/chapter18/README.md) | 18.1、18.2、18.3、18.4、18.5、18.6、18.7、18.8 |
| 19 | [优化](part05-optimization-math/chapter19/README.md) | 19.A、19.1、19.2、19.3、19.4、19.5、19.6、19A、19A.1、19A.2、19A.3、19A.4、19A.5、19A.6、19A.7、19A.8、19A.9、拓展阅读文献、19.7、19.8、19.9、19.B |
| 20 | [概率与统计学习](part06-probability-statistics/chapter20/README.md) | 20.1、20.2、20.3、20.4、20.5、20.6、20.7、20.8、20.9、20.10、20.11、20.12 |
| 21 | [信息论与散度](part06-probability-statistics/chapter21/README.md) | 21.1、21.2、21.3、21.4、21.5、21.6、21A、21A.1、21A.2、21A.3、21A.4、21A.5、21A.6、21A.7、21A.8、21A.9、拓展阅读文献、21.7、21.8、21.A |
| 22 | [深度网络的表达、优化与泛化](part06-probability-statistics/chapter22/README.md) | 22.1、22.2、22.3、22.4、22.5、22.6、22.7、22.A、22.B、22.C、22.D |
| 23 | [概率图模型与结构化推断](part07-structured-inference/chapter23/README.md) | 23.1、23.2、23.3、23.4、23.5、23.6、23.7、23.A、23.B、23.C、23.D |
| 24 | [高斯过程](part07-structured-inference/chapter24/README.md) | 24.1、24.2、24.3、24.A |
| 25 | [预测不确定性与风险决策](part07-structured-inference/chapter25/README.md) | 25.1、25.2、25.3、25.4、25.5、25.6、25.7、25.A、25.B、25.C、25.D |
| 26 | [强化学习](part08-reinforcement-control/chapter26/README.md) | 26.A、26.1、26.2、26.3、26.4、26.5、26.6、26.7、26.8、26.9 |
| 27 | [深度强化学习](part08-reinforcement-control/chapter27/README.md) | 27.1、27.2、27.3、27.4、27.5、27.6、27.7、27.8、27.9 |
| 28 | [使用预训练语言模型](part09-language-models/chapter28/README.md) | 28.A、28.1、28.2、28.3、28.4、28.5、28.6、28.7、28.B |
| 29 | [编码器、嵌入与检索](part09-language-models/chapter29/README.md) | 29.A、29.1、29.2、29.3、29.4、29A、29A.1、29A.2、29A.3、29A.4、29A.5、29A.6、29A.7、29A.8、29A.9、拓展阅读文献、29.5、29.6、29.7、29.B |
| 30 | [语言模型的数据](part09-language-models/chapter30/README.md) | 30.A、30.1、30.2、30.3、30.4、30.5、30.6、30.B |
| 31 | [预训练](part09-language-models/chapter31/README.md) | 31.A、31.1、31.2、31.3、31.4、31.5、31.6、31.B |
| 32 | [训练与推理硬件](part10-hardware-parallel/chapter32/README.md) | 32.A、32.1、32.2、32.3、32.4、32.5、32.6、32.7、32.8、32.B |
| 33 | [超越单节点的并行](part10-hardware-parallel/chapter33/README.md) | 33.1、33.2、33.3、33.4、33.5、33.6、33.7、33.8、33.9、33.10、33.A、33.B、33.D、33.E |
| 34 | [微调](part11-preference-verification/chapter34/README.md) | 34.1、34.2、34.3、34.4、34.5、34.6、34.7、34.A、34.B、34.D、34.E |
| 35 | [偏好优化与强化学习](part11-preference-verification/chapter35/README.md) | 35.1、35.2、35.3、35.4、35.5、35.6、35.7、35.8、35.A、35.B、35.D、35.E |
| 36 | [蒸馏与推理](part11-preference-verification/chapter36/README.md) | 36.1、36.2、36.3、36.4、36.5、36.6、36.A、36.B、36.D、36.E |
| 37 | [模型压缩](part12-compression-inference/chapter37/README.md) | 37.1、37.2、37.3、37.4、37.5、37.6、37.7、37.A、37.B、37.D、37.E |
| 38 | [高效推理](part12-compression-inference/chapter38/README.md) | 38.1、38.2、38.3、38.4、38.5、38.6、38.7、38.8、38.A、38.B、38.D、38.E |
| 39 | [推理服务系统](part12-compression-inference/chapter39/README.md) | 39.1、39.2、39.3、39.4、39.5、39.6、39.7、39.8、39.9、39.A、39.B、39.D、39.E |
| 40 | [进阶架构](part12-compression-inference/chapter40/README.md) | 40.1、40.2、40.3、40.4、40.5、40.6、40.7、40.8、40.A、40.B、40.D、40.E |
| 41 | [智能体与工具使用](part13-agents-reasoning/chapter41/README.md) | 41.1、41.2、41.3、41.4、41.5、41.A、41.B、41.D、41.E、41.F |
| 42 | [检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md) | 42.1、42.2、42.3、42.4、42.5、42A、42A.1、42A.2、42A.3、42A.4、拓展阅读文献、42.6、42.7、42.A、42.B、42.D、42.E |
| 43 | [多智能体协作](part13-agents-reasoning/chapter43/README.md) | 43.1、43.2、43.3、43.4、43.5、43.6、43.7、43.A、43.B、43.D、43.E |
| 44 | [智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md) | 44.1、44.2、44.3、44.4、44.5、44.6、44.7、44.A、44.B、44.D、44.E |
| 45 | [智能体的评估与安全](part13-agents-reasoning/chapter45/README.md) | 45.1、45.2、45.3、45.4、45.5、45.6、45.7、45.8、45.A、45.B、45.D、45.E |
| 46 | [数学推理、形式验证与算法发现](part13-agents-reasoning/chapter46/README.md) | 46.1、46.2、46.3、46.4、46.5、46.6、46.7、46.8、46.A、46.B、46.C、46.D |
| 47 | [自编码器与表示学习](part14-representation-transfer/chapter47/README.md) | 47.1、47.2、47.3、47.4、47.5、47.6、47.7、47.A、47.B、47.C、47.D |
| 48 | [自监督预训练与半监督学习](part14-representation-transfer/chapter48/README.md) | 48.1、48.2、48.3、48.4、48.5、48.6、48.7、48.8、48.A、48.B、48.C、48.D |
| 49 | [迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md) | 49.1、49.2、49.3、49.4、49.5、49.6、49.7、49.A、49.B、49.C、49.D |
| 50 | [多任务、少样本与元学习](part14-representation-transfer/chapter50/README.md) | 50.1、50.2、50.3、50.4、50.5、50.6、50.7、50.A、50.B、50.C、50.D |
| 51 | [持续学习、能力保持与数据遗忘](part14-representation-transfer/chapter51/README.md) | 51.1、51.2、51.3、51.4、51.5、51.6、51.7、51.8、51.A、51.B、51.C、51.D |
| 52 | [神经机器翻译与多语学习](part14-representation-transfer/chapter52/README.md) | 52.1、52.2、52.3、52.4、52.5、52.6、52.7、52.8、52.A、52.B、52.C、52.D |
| 53 | [结构化预测与信息抽取](part14-representation-transfer/chapter53/README.md) | 53.1、53.2、53.3、53.4、53.5、53.6、53.7、53.8、53.9、53.B、53.C、53.D、53.E |
| 54 | [图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md) | 54.1、54.2、54.3、54.4、54.5、54.6、54.7、54.8、54.9、54.10、54.11、54.12、54.A、54.B、54.C、54.D |
| 55 | [几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md) | 55.1、55.2、55.3、55.4、55.5、55.6、55.7、55.A、55.B、55.C、55.D |
| 56 | [推荐系统](part15-graph-recommendation/chapter56/README.md) | 56.1、56.2、56.3、56.4、56.5、56.6、56.7、56.8、56.9、56.10、56.A |
| 57 | [现代推荐、排序与生成式检索](part15-graph-recommendation/chapter57/README.md) | 57.1、57.2、57.3、57.4、57.5、57.6、57.7、57.8、57.A、57.B、57.C、57.D |
| 58 | [表格数据、不平衡分类与稀有事件](part15-graph-recommendation/chapter58/README.md) | 58.1、58.2、58.3、58.4、58.5、58.6、58.7、58.8、58.A、58.B、58.C、58.D |
| 59 | [时间序列预测、插补与异常检测](part15-graph-recommendation/chapter59/README.md) | 59.1、59.2、59.3、59.4、59.5、59.6、59.7、59.8、59.9、59.A、59.B、59.C、59.D |
| 60 | [动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md) | 60.A、60.1、60.2、60.3、60.4、60.5、60.6、60.7、60.8 |
| 61 | [隐变量生成模型、可逆流与能量模型](part16-dynamics-generation/chapter61/README.md) | 61.1、61.2、61.3、61.4、61.5、61.6、61.7、61.8、61.A、61.B、61.C、61.D |
| 62 | [联想记忆、玻尔兹曼机与深度信念网络](part16-dynamics-generation/chapter62/README.md) | 62.1、62.2、62.3、62.4、62.5、62.6、62.7、62.8、62.A、62.B、62.C、62.D |
| 63 | [生成对抗网络](part16-dynamics-generation/chapter63/README.md) | 63.A、63.1、63.2、63.3、63.4、63.5、63A、63A.1、63A.2、63A.3、63A.4、拓展阅读文献、63.6、63.7、63.8、63.B |
| 64 | [扩散模型](part16-dynamics-generation/chapter64/README.md) | 64.1、64.2、64.3、64.4、64.5、64.6、64.7、64.8、64A、64A.1、64A.2、64A.3、64A.4、64A.5、64A.6、64A.7、64A.8、64A.9、拓展阅读文献、64.9、64B、64B.1、64B.2、64B.3、64B.4、64B.5、64B.6、64B.7、64B.8、64B.9、拓展阅读文献、64.10、64.A |
| 65 | [图像与声音的自回归生成](part16-dynamics-generation/chapter65/README.md) | 65.1、65.2、65.3、65.4、65.5、65.6、65.7、65.8、65.A、65.B、65.C、65.D |
| 66 | [自回归扩散与分块生成](part16-dynamics-generation/chapter66/README.md) | 66.1、66.2、66.3、66.4、66.5、66.6、66.7、66.8、66.9、66.10、66.A、66.B、66.C、66.D |
| 67 | [现代目标检测与可提示分割](part17-multimodal/chapter67/README.md) | 67.1、67.2、67.3、67.4、67.5、67.6、67.7、67.A、67.B、67.C、67.D |
| 68 | [三维视觉与神经渲染](part17-multimodal/chapter68/README.md) | 68.1、68.2、68.3、68.4、68.5、68.6、68.7、68.8、68.A、68.B、68.C、68.D |
| 69 | [视频理解与视频生成](part17-multimodal/chapter69/README.md) | 69.1、69.2、69.3、69.4、69.5、69.6、69.7、69.A、69.B、69.C、69.D |
| 70 | [语音识别、音频表示与合成](part17-multimodal/chapter70/README.md) | 70.1、70.2、70.3、70.4、70.5、70.6、70.7、70.8、70.A、70.B、70.C、70.D |
| 71 | [视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md) | 71.1、71.2、71.3、71.4、71.5、71.6、71.7、71.A、71.B、71.C、71.D |
| 72 | [多模态融合、生成与交互](part17-multimodal/chapter72/README.md) | 72.1、72.2、72.3、72.4、72.5、72.6、72.7、72.A、72.B、72.C、72.D |
| 73 | [可解释性、特征归因与机制分析](part18-interpretability-failure/chapter73/README.md) | 73.1、73.2、73.3、73.4、73.5、73.6、73.7、73.A、73.B、73.C、73.D |
| 74 | [因果推断与因果表示学习](part18-interpretability-failure/chapter74/README.md) | 74.1、74.2、74.3、74.4、74.5、74.6、74.7、74.A、74.B、74.C、74.D |
| 75 | [对抗鲁棒性与模型失效分析](part18-interpretability-failure/chapter75/README.md) | 75.1、75.2、75.3、75.4、75.5、75.6、75.7、75.A、75.B、75.C、75.D |
| 76 | [世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md) | 76.1、76.2、76.3、76.4、76.5、76.6、76.7、76.8、76.A、76.B、76.C、76.D |
| 77 | [世界模型（二）想象、搜索与长程决策](part19-world-models-embodied/chapter77/README.md) | 77.1、77.2、77.3、77.4、77.5、77.6、77.7、77.8、77.A、77.B、77.C、77.D |
| 78 | [世界模型（三）可交互视频与模拟环境](part19-world-models-embodied/chapter78/README.md) | 78.1、78.2、78.3、78.4、78.5、78.6、78.7、78.8、78.A、78.B、78.C、78.D |
| 79 | [具身智能与视觉语言动作模型](part19-world-models-embodied/chapter79/README.md) | 79.1、79.2、79.3、79.4、79.5、79.6、79.7、79.8、79.A、79.B、79.C、79.D |
| 80 | [从 AlphaGo 到隐藏信息博弈](part19-world-models-embodied/chapter80/README.md) | 80.1、80.2、80.3、80.4、80.5、80.6、80.7、80.8、80.A、80.B、80.C、80.D |
| 81 | [科学机器学习与神经算子](part20-science/chapter81/README.md) | 81.1、81.2、81.3、81.4、81.5、81.6、81.7、81.8、81.A、81.B、81.C、81.D |
| 82 | [分子与材料的几何表示学习](part20-science/chapter82/README.md) | 82.1、82.2、82.3、82.4、82.5、82.6、82.7、82.8、82.9、82.10、82.A、82.B、82.C、82.D |
| 83 | [AlphaFold 与蛋白质结构预测](part20-science/chapter83/README.md) | 83.1、83.2、83.3、83.4、83.5、83.6、83.7、83.8、83.9、83.10、83.A、83.B、83.C、83.D |
| 84 | [全球天气预报与地球系统建模](part20-science/chapter84/README.md) | 84.1、84.2、84.3、84.4、84.5、84.6、84.7、84.8、84.9、84.A、84.B、84.C、84.D |
| 85 | [成像逆问题与学习重建](part20-science/chapter85/README.md) | 85.1、85.2、85.3、85.4、85.5、85.6、85.7、85.8、85.A、85.B、85.C、85.D |
| 86 | [隐私、联邦学习与群体公平](part21-privacy-fairness/chapter86/README.md) | 86.1、86.2、86.3、86.4、86.5、86.6、86.7、86.A、86.B、86.C、86.D |
| 87 | [从数据质量到上线后的模型维护](part21-privacy-fairness/chapter87/README.md) | 87.1、87.2、87.3、87.4、87.5、87.6、87.7、87.A、87.B、87.C、87.D |

## 文档建设进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 第一阶段 | README、封面 Banner、完整目录、版权署名、Releases 准备（原始 LaTeX 工程仅作转换来源，不入库） | 已完成 |
| 第二阶段 | 87 章正文转为 GitHub Markdown（保留公式、图片、交叉引用） | 已完成 |
| 第三阶段 | MkDocs Material + GitHub Pages 在线阅读网站 | 已完成 |
| 第四阶段 | 87 章 Notebook、学习路线/知识图谱/架构图索引/经典论文表/公式速查、章节独立下载、社区勘误页 | 已完成（已撤除英文阅读版；Notebook 未执行） |
| 全面修订 | 篇—章归属重排与旧链接重定向、站点公式转义、勘误 Issue 与标签、longtable/allowbreak/代码围栏清理、搜索索引瘦身、站点范围声明、CI 审计 | 已完成（2026-12-17） |

## 目录规范

~~~text
docs/
├── index.md                # 本文件
├── contents.md             # 完整目录（链接到每个单元）
├── references.md           # 参考文献
├── learning-paths.md       # 学习路线（脚本生成）
├── knowledge-graph.md      # 知识图谱与先修关系（脚本生成）
├── architecture-index.md   # 模型架构图索引（脚本生成）
├── classic-papers.md       # 经典论文与章节对应表（脚本生成）
├── math-cheatsheet.md      # 数学公式速查（脚本生成）
├── errata.md               # 社区勘误与版本记录（脚本生成）
├── downloads.md            # 章节独立下载说明（脚本生成）
├── javascripts/            # MathJax 配置
└── part01-foundations/ ... # 21 篇；每章一个目录
    └── chapterNN/           # README.md 章首页 + 逐单元 Markdown
~~~

> 约定：`docs/` 下的正文由 `scripts/convert_latex_to_md.py` 自未分发的 LaTeX 源生成；第四阶段的 `notebooks/`、导读页面与 `references/*.json` 分别由 `scripts/build_notebooks.py`、`scripts/build_guides.py` 生成。发现错误请按 [社区勘误与版本记录](errata.md) 提交 Issue 或修改对应 Markdown/脚本。

## 版权与署名

本书改编自 smolix/d2l-neu 与《动手学深度学习》第二版，教材许可为 CC BY-SA 4.0。完整署名表见 [README.md](../README.md#署名与许可)，修改说明与第三方材料待核查事项见 [NOTICE.md](../NOTICE.md)。
