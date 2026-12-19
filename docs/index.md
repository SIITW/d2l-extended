<div class="d2l-hero" markdown="1">

# 动手学深度学习：拓展与前沿

<p class="d2l-hero-sub"><em>Dive into Deep Learning · Extended Edition</em> — 以 D2L 第二版与 <code>smolix/d2l-neu</code> 为底本的中文增订版，从线性回归一路贯通大模型、智能体、世界模型与科学智能。</p>

<div class="d2l-hero-stats">
  <span class="d2l-stat-pill">21 篇 · 87 章 · 807 节</span>
  <span class="d2l-stat-pill">15 个数学专题</span>
  <span class="d2l-stat-pill">4,161 个编号公式</span>
  <span class="d2l-stat-pill">2,026 幅矢量与原书插图</span>
</div>

<div class="d2l-actions" markdown="1">
[开始阅读第 1 章](part01-foundations/chapter01/README.md){ .md-button .md-button--primary }
[快速上手指南](getting-started.md){ .md-button }
[白盒子实战实验](labs-guide.md){ .md-button }
[前沿工程专题](frontier-engineering.md){ .md-button }
[下载整书 PDF (v1.0.0)](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0){ .md-button }
</div>

<div class="d2l-hero-banner" markdown="1">
![《动手学深度学习：拓展与前沿》横向封面 Banner](../assets/banner/banner.webp)
</div>

</div>

## 导读与学习工具

<div class="grid cards" markdown="1">

-   **快速上手与环境准备**

    ---

    12 章核心主线、Python / PyTorch 分层安装、国内镜像配置、按硬件分级建议与数学符号速查表。

    [打开快速上手指南 →](getting-started.md)

-   **前沿工程专题（6 篇深度章）**

    ---

    6 篇独立增订章覆盖 [上下文工程](frontier/context-engineering.md)、[Agent Harness/MCP/A2A](frontier/agent-harness-protocols.md)、[Agentic RL/OPD](frontier/agentic-rl-opd.md)、[推理引擎与微调](frontier/inference-and-finetuning.md)、[全栈 RAG](frontier/fullstack-rag.md) 与 [具身 VLA](frontier/embodied-vla-toolchain.md)。

    [进入前沿工程专题总览 →](frontier-engineering.md)

-   **零 GPU 白盒子实战实验（8 个脚本）**

    ---

    把黑盒框架外壳拧开看齿轮：8 个纯 Python 标准库可跑脚本（BPE+GQA、GRPO/DAPO、RadixAttention、混合 RAG、MCP Harness、LoRA+量化、工具掩码+OPD、2D 具身 ACT），内置数学不变量断言。

    [阅读白盒子实验指南 →](labs-guide.md)

-   **按方向选学习路线**

    ---

    按大模型、视觉多模态、RL/世界模型、系统推理、数学理论、科学智能与可信运维规划 7 条推荐路径。

    [查看 7 条学习路线 →](learning-paths.md)

-   **全书知识图谱**

    ---

    87 章节点与 201 条推荐先修边的交互式 Mermaid 图谱，快速定位前置依赖与后继章节。

    [浏览先修关系图 →](knowledge-graph.md)

-   **数学公式速查**

    ---

    集中整理线性代数、微积分、优化理论、概率统计、信息论与深度学习常用核心公式。

    [打开公式速查表 →](math-cheatsheet.md)

-   **经典论文与章节对应**

    ---

    按 21 篇归类的 613 篇代表性论文与经典著作，支持直达 arXiv / DOI 与书中对应章节。

    [按篇检索经典论文 →](classic-papers.md)

-   **模型架构图索引**

    ---

    按篇精选全书 280 幅核心 TikZ 矢量架构图与计算流程图，点击直达正文与高清 SVG。

    [查看架构图索引 →](architecture-index.md)

-   **离线阅读与 Notebook**

    ---

    获取 9,203 页整书 PDF（v1.0.0）、87 章配套 Jupyter Notebook（4,529 代码单元，语法告警已压降至 12）及单章 ZIP 导出命令。

    [获取离线资源 →](downloads.md)

</div>

## 全书篇章导览

全书 21 篇按主题归为四大模块；点击任意章节直达章首页，查看逐节目录请前往 [完整目录（807 节）](contents.md)。

### 模块一：基础与架构

第 1–8 篇 · 从数学与张量基础到卷积视觉、注意力、Transformer、状态空间模型与强化学习

<div class="d2l-part-grid" markdown="1">

<div class="d2l-part-card" markdown="1">

#### 第 1 篇　从数据到神经网络

- <span class="d2l-ch-num">01</span> [预备知识](part01-foundations/chapter01/README.md)
- <span class="d2l-ch-num">02</span> [线性回归](part01-foundations/chapter02/README.md)
- <span class="d2l-ch-num">03</span> [线性分类](part01-foundations/chapter03/README.md)
- <span class="d2l-ch-num">04</span> [多层感知机](part01-foundations/chapter04/README.md)
- <span class="d2l-ch-num">05</span> [计算](part01-foundations/chapter05/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 2 篇　从像素到物体

- <span class="d2l-ch-num">06</span> [卷积神经网络](part02-vision/chapter06/README.md)
- <span class="d2l-ch-num">07</span> [现代卷积神经网络](part02-vision/chapter07/README.md)
- <span class="d2l-ch-num">08</span> [计算机视觉](part02-vision/chapter08/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 3 篇　序列、注意力与状态

- <span class="d2l-ch-num">09</span> [序列模型](part03-sequences-attention/chapter09/README.md)
- <span class="d2l-ch-num">10</span> [注意力](part03-sequences-attention/chapter10/README.md)
- <span class="d2l-ch-num">11</span> [Transformer](part03-sequences-attention/chapter11/README.md)
- <span class="d2l-ch-num">12</span> [状态空间模型](part03-sequences-attention/chapter12/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 4 篇　训练算法与计算性能

- <span class="d2l-ch-num">13</span> [优化算法](part04-training-performance/chapter13/README.md)
- <span class="d2l-ch-num">14</span> [计算性能](part04-training-performance/chapter14/README.md)
- <span class="d2l-ch-num">15</span> [深度学习工具](part04-training-performance/chapter15/README.md)
- <span class="d2l-ch-num">16</span> [超参数优化](part04-training-performance/chapter16/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 5 篇　从线性代数到优化理论

- <span class="d2l-ch-num">17</span> [线性代数](part05-optimization-math/chapter17/README.md)
- <span class="d2l-ch-num">18</span> [微积分与自动微分](part05-optimization-math/chapter18/README.md)
- <span class="d2l-ch-num">19</span> [优化](part05-optimization-math/chapter19/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 6 篇　概率、信息与统计学习

- <span class="d2l-ch-num">20</span> [概率与统计学习](part06-probability-statistics/chapter20/README.md)
- <span class="d2l-ch-num">21</span> [信息论与散度](part06-probability-statistics/chapter21/README.md)
- <span class="d2l-ch-num">22</span> [深度网络的表达、优化与泛化](part06-probability-statistics/chapter22/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 7 篇　结构化推断与不确定性

- <span class="d2l-ch-num">23</span> [概率图模型与结构化推断](part07-structured-inference/chapter23/README.md)
- <span class="d2l-ch-num">24</span> [高斯过程](part07-structured-inference/chapter24/README.md)
- <span class="d2l-ch-num">25</span> [预测不确定性与风险决策](part07-structured-inference/chapter25/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 8 篇　强化学习与控制

- <span class="d2l-ch-num">26</span> [强化学习](part08-reinforcement-control/chapter26/README.md)
- <span class="d2l-ch-num">27</span> [深度强化学习](part08-reinforcement-control/chapter27/README.md)

</div>

</div>

### 模块二：大模型与智能体

第 9–13 篇 · 预训练数据、并行硬件、微调对齐、压缩推理系统与多智能体可验证推理

<div class="d2l-part-grid" markdown="1">

<div class="d2l-part-card" markdown="1">

#### 第 9 篇　从使用语言模型到预训练

- <span class="d2l-ch-num">28</span> [使用预训练语言模型](part09-language-models/chapter28/README.md)
- <span class="d2l-ch-num">29</span> [编码器、嵌入与检索](part09-language-models/chapter29/README.md)
- <span class="d2l-ch-num">30</span> [语言模型的数据](part09-language-models/chapter30/README.md)
- <span class="d2l-ch-num">31</span> [预训练](part09-language-models/chapter31/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 10 篇　训练硬件与分布式并行

- <span class="d2l-ch-num">32</span> [训练与推理硬件](part10-hardware-parallel/chapter32/README.md)
- <span class="d2l-ch-num">33</span> [超越单节点的并行](part10-hardware-parallel/chapter33/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 11 篇　从示范、偏好与验证中学习

- <span class="d2l-ch-num">34</span> [微调](part11-preference-verification/chapter34/README.md)
- <span class="d2l-ch-num">35</span> [偏好优化与强化学习](part11-preference-verification/chapter35/README.md)
- <span class="d2l-ch-num">36</span> [蒸馏与推理](part11-preference-verification/chapter36/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 12 篇　压缩、推理与架构权衡

- <span class="d2l-ch-num">37</span> [模型压缩](part12-compression-inference/chapter37/README.md)
- <span class="d2l-ch-num">38</span> [高效推理](part12-compression-inference/chapter38/README.md)
- <span class="d2l-ch-num">39</span> [推理服务系统](part12-compression-inference/chapter39/README.md)
- <span class="d2l-ch-num">40</span> [进阶架构](part12-compression-inference/chapter40/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 13 篇　智能体与可验证推理

- <span class="d2l-ch-num">41</span> [智能体与工具使用](part13-agents-reasoning/chapter41/README.md)
- <span class="d2l-ch-num">42</span> [检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md)
- <span class="d2l-ch-num">43</span> [多智能体协作](part13-agents-reasoning/chapter43/README.md)
- <span class="d2l-ch-num">44</span> [智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md)
- <span class="d2l-ch-num">45</span> [智能体的评估与安全](part13-agents-reasoning/chapter45/README.md)
- <span class="d2l-ch-num">46</span> [数学推理、形式验证与算法发现](part13-agents-reasoning/chapter46/README.md)

</div>

</div>

### 模块三：多模态与生成

第 14–17 篇 · 表示迁移、图与几何学习、推荐时序、扩散/流生成与 3D/视频/语音/VLM

<div class="d2l-part-grid" markdown="1">

<div class="d2l-part-card" markdown="1">

#### 第 14 篇　表示学习、迁移与语言应用

- <span class="d2l-ch-num">47</span> [自编码器与表示学习](part14-representation-transfer/chapter47/README.md)
- <span class="d2l-ch-num">48</span> [自监督预训练与半监督学习](part14-representation-transfer/chapter48/README.md)
- <span class="d2l-ch-num">49</span> [迁移学习、领域自适应与领域泛化](part14-representation-transfer/chapter49/README.md)
- <span class="d2l-ch-num">50</span> [多任务、少样本与元学习](part14-representation-transfer/chapter50/README.md)
- <span class="d2l-ch-num">51</span> [持续学习、能力保持与数据遗忘](part14-representation-transfer/chapter51/README.md)
- <span class="d2l-ch-num">52</span> [神经机器翻译与多语学习](part14-representation-transfer/chapter52/README.md)
- <span class="d2l-ch-num">53</span> [结构化预测与信息抽取](part14-representation-transfer/chapter53/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 15 篇　图、推荐与结构化数据

- <span class="d2l-ch-num">54</span> [图神经网络与关系学习](part15-graph-recommendation/chapter54/README.md)
- <span class="d2l-ch-num">55</span> [几何深度学习与等变网络](part15-graph-recommendation/chapter55/README.md)
- <span class="d2l-ch-num">56</span> [推荐系统](part15-graph-recommendation/chapter56/README.md)
- <span class="d2l-ch-num">57</span> [现代推荐、排序与生成式检索](part15-graph-recommendation/chapter57/README.md)
- <span class="d2l-ch-num">58</span> [表格数据、不平衡分类与稀有事件](part15-graph-recommendation/chapter58/README.md)
- <span class="d2l-ch-num">59</span> [时间序列预测、插补与异常检测](part15-graph-recommendation/chapter59/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 16 篇　连续动力学与生成机制

- <span class="d2l-ch-num">60</span> [动力学：微分方程与生成流](part16-dynamics-generation/chapter60/README.md)
- <span class="d2l-ch-num">61</span> [隐变量生成模型、可逆流与能量模型](part16-dynamics-generation/chapter61/README.md)
- <span class="d2l-ch-num">62</span> [联想记忆、玻尔兹曼机与深度信念网络](part16-dynamics-generation/chapter62/README.md)
- <span class="d2l-ch-num">63</span> [生成对抗网络](part16-dynamics-generation/chapter63/README.md)
- <span class="d2l-ch-num">64</span> [扩散模型](part16-dynamics-generation/chapter64/README.md)
- <span class="d2l-ch-num">65</span> [图像与声音的自回归生成](part16-dynamics-generation/chapter65/README.md)
- <span class="d2l-ch-num">66</span> [自回归扩散与分块生成](part16-dynamics-generation/chapter66/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 17 篇　视觉、语音与多模态学习

- <span class="d2l-ch-num">67</span> [现代目标检测与可提示分割](part17-multimodal/chapter67/README.md)
- <span class="d2l-ch-num">68</span> [三维视觉与神经渲染](part17-multimodal/chapter68/README.md)
- <span class="d2l-ch-num">69</span> [视频理解与视频生成](part17-multimodal/chapter69/README.md)
- <span class="d2l-ch-num">70</span> [语音识别、音频表示与合成](part17-multimodal/chapter70/README.md)
- <span class="d2l-ch-num">71</span> [视觉语言模型与跨模态对齐](part17-multimodal/chapter71/README.md)
- <span class="d2l-ch-num">72</span> [多模态融合、生成与交互](part17-multimodal/chapter72/README.md)

</div>

</div>

### 模块四：前沿与科学智能

第 18–21 篇 · 可解释性与因果、世界模型与具身智能、AI for Science 与可信上线维护

<div class="d2l-part-grid" markdown="1">

<div class="d2l-part-card" markdown="1">

#### 第 18 篇　解释、干预与模型失效

- <span class="d2l-ch-num">73</span> [可解释性、特征归因与机制分析](part18-interpretability-failure/chapter73/README.md)
- <span class="d2l-ch-num">74</span> [因果推断与因果表示学习](part18-interpretability-failure/chapter74/README.md)
- <span class="d2l-ch-num">75</span> [对抗鲁棒性与模型失效分析](part18-interpretability-failure/chapter75/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 19 篇　世界模型、博弈与具身智能

- <span class="d2l-ch-num">76</span> [世界模型（一）从观测学习潜在动力学](part19-world-models-embodied/chapter76/README.md)
- <span class="d2l-ch-num">77</span> [世界模型（二）想象、搜索与长程决策](part19-world-models-embodied/chapter77/README.md)
- <span class="d2l-ch-num">78</span> [世界模型（三）可交互视频与模拟环境](part19-world-models-embodied/chapter78/README.md)
- <span class="d2l-ch-num">79</span> [具身智能与视觉语言动作模型](part19-world-models-embodied/chapter79/README.md)
- <span class="d2l-ch-num">80</span> [从 AlphaGo 到隐藏信息博弈](part19-world-models-embodied/chapter80/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 20 篇　科学计算与结构预测

- <span class="d2l-ch-num">81</span> [科学机器学习与神经算子](part20-science/chapter81/README.md)
- <span class="d2l-ch-num">82</span> [分子与材料的几何表示学习](part20-science/chapter82/README.md)
- <span class="d2l-ch-num">83</span> [AlphaFold 与蛋白质结构预测](part20-science/chapter83/README.md)
- <span class="d2l-ch-num">84</span> [全球天气预报与地球系统建模](part20-science/chapter84/README.md)
- <span class="d2l-ch-num">85</span> [成像逆问题与学习重建](part20-science/chapter85/README.md)

</div>

<div class="d2l-part-card" markdown="1">

#### 第 21 篇　隐私、公平与上线维护

- <span class="d2l-ch-num">86</span> [隐私、联邦学习与群体公平](part21-privacy-fairness/chapter86/README.md)
- <span class="d2l-ch-num">87</span> [从数据质量到上线后的模型维护](part21-privacy-fairness/chapter87/README.md)

</div>

</div>

---

## 关于本版与许可

- **非官方中文增订版**：改编自 `smolix/d2l-neu` 与 Alexander J. Smola《动手学深度学习》第二版，教材许可遵循 [CC BY-SA 4.0](../LICENSE)，完整署名与修改说明见 [NOTICE.md](../NOTICE.md) 与 [项目主页](../README.md)。
- **在线版覆盖范围**：本站收录全书 **87 章正文**（含 15 个数学专题、课后习题与 [参考文献](references.md)）；整书 PDF 另含卷首说明、安装指南、符号表与后置附录/索引。
- **反馈与勘误**：如发现公式、翻译或链接问题，欢迎前往 [勘误与反馈](errata.md) 提交 Issue；AI 编程工具可直接读取站点根目录的 [llms.txt](llms.txt)。
