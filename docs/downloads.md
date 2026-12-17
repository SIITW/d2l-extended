# 章节独立下载与离线阅读

除在线阅读外，本书支持多种**按章获取**的方式。原始 LaTeX 源码与整书 PDF 不进入 Git 仓库，
通过 GitHub Releases 提供；仓库内只保存由未分发的 LaTeX 生成的 Markdown 与资源文件。

## 方式一：在线按章阅读（推荐）

在 [完整目录](contents.md) 或左侧导航中进入任意一章；每章首页提供本章各节、数学专题、习题与参考文献的入口。
在线阅读站点：<https://siitw.github.io/d2l-extended/>。

## 方式二：按原始文件下载 Markdown

每一章的 Markdown 位于 `docs/` 下按篇组织的目录中。例如第 1 章在
[`docs/part01-foundations/chapter01/`](https://github.com/SIITW/d2l-extended/tree/main/docs/part01-foundations/chapter01)。
在文件页面点击 **Raw** 即可下载单个 `.md`，或使用 GitHub 的 **Download ZIP** 下载整个仓库。
若希望离线保持图片与跨章链接可用，建议整仓克隆（浅克隆即可）：

~~~bash
git clone --depth 1 https://github.com/SIITW/d2l-extended.git
cd d2l-extended
~~~

## 方式三：按章打包成 ZIP（脚本导出）

仓库提供 [`scripts/export_chapter.py`](https://github.com/SIITW/d2l-extended/blob/main/scripts/export_chapter.py)，
把指定章节的 Markdown（含章首页、各节、数学专题、习题与本章参考文献）以及它们引用的图片打包成一个 ZIP。
ZIP 保持仓库根相对路径（`docs/...` 与 `assets/...`），解压后 Markdown 中的相对图片链接可直接使用。

~~~bash
# 导出单章（章号 1–87），输出到 dist/chapters/
python3 scripts/export_chapter.py --chapter 11

# 一次导出全部 87 章
python3 scripts/export_chapter.py --all
~~~

输出文件名为 `dist/chapters/d2l-extended-chapterNN.zip`。说明：

- 导出的 ZIP **不提交到 Git**（已加入 `.gitignore`），请以脚本现场生成的结果为准；
- 章内指向其他章的链接会原样保留，若只解压单章 ZIP，这些跨章链接会失效——需要全量离线时请使用方式二整仓克隆；
- 每个 ZIP 根目录附带 `README.txt`，说明来源、许可与路径约定。

## 方式四：整书 PDF 与 LaTeX 原始工程

整书 PDF 与 LaTeX 原始工程体积较大，**不纳入 Git 历史**，请从 GitHub Releases 获取：
[v1.0.0 发行版](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0)（`D2L-Extended-v1.0.0-zh.pdf` 与 `D2L-Extended-v1.0.0-LaTeX.zip`）。
在线 Markdown 版可能与本地 PDF 在排版、页码与后续修正上存在差异，引用时请注明版本或访问日期。

## 方式五：配套 Notebook

每章的 Jupyter Notebook 位于 [`notebooks/`](https://github.com/SIITW/d2l-extended/tree/main/notebooks)，按篇分目录组织：
例如第 11 章对应 `notebooks/part03-sequences-attention/chapter11.ipynb`。索引与已知限制见
[notebooks/README.md](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md)。
Notebook 由正文代码块自动生成、**未执行**，部分单元是依赖上下文的片段；运行前请安装 PyTorch 与 `d2l`，并准备相应数据集/GPU。

## 方式六：英文阅读版

英文版位于 [English Edition](en/index.md)，同时提供
[英文完整目录](en/contents.md) 与 [英文参考文献](en/references.md)。英文版镜像上游英文阅读版，
**不包含**中文增订章节的英文翻译。

## 各章导出命令索引

| 章 | 标题 | 章首页 | 本地导出命令 |
|---:|---|---|---|
| 1 | 第 1 章　预备知识 | [打开](part01-foundations/chapter01/README.md) | `python3 scripts/export_chapter.py --chapter 1` |
| 2 | 第 2 章　线性回归 | [打开](part01-foundations/chapter02/README.md) | `python3 scripts/export_chapter.py --chapter 2` |
| 3 | 第 3 章　线性分类 | [打开](part01-foundations/chapter03/README.md) | `python3 scripts/export_chapter.py --chapter 3` |
| 4 | 第 4 章　多层感知机 | [打开](part01-foundations/chapter04/README.md) | `python3 scripts/export_chapter.py --chapter 4` |
| 5 | 第 5 章　计算 | [打开](part01-foundations/chapter05/README.md) | `python3 scripts/export_chapter.py --chapter 5` |
| 6 | 第 6 章　卷积神经网络 | [打开](part02-vision/chapter06/README.md) | `python3 scripts/export_chapter.py --chapter 6` |
| 7 | 第 7 章　现代卷积神经网络 | [打开](part02-vision/chapter07/README.md) | `python3 scripts/export_chapter.py --chapter 7` |
| 32 | 第 32 章　训练与推理硬件 | [打开](part02-vision/chapter32/README.md) | `python3 scripts/export_chapter.py --chapter 32` |
| 8 | 第 8 章　计算机视觉 | [打开](part03-sequences-attention/chapter08/README.md) | `python3 scripts/export_chapter.py --chapter 8` |
| 10 | 第 10 章　注意力 | [打开](part03-sequences-attention/chapter10/README.md) | `python3 scripts/export_chapter.py --chapter 10` |
| 11 | 第 11 章　Transformer | [打开](part03-sequences-attention/chapter11/README.md) | `python3 scripts/export_chapter.py --chapter 11` |
| 12 | 第 12 章　状态空间模型 | [打开](part03-sequences-attention/chapter12/README.md) | `python3 scripts/export_chapter.py --chapter 12` |
| 9 | 第 9 章　序列模型 | [打开](part04-training-performance/chapter09/README.md) | `python3 scripts/export_chapter.py --chapter 9` |
| 13 | 第 13 章　优化算法 | [打开](part04-training-performance/chapter13/README.md) | `python3 scripts/export_chapter.py --chapter 13` |
| 39 | 第 39 章　推理服务系统 | [打开](part04-training-performance/chapter39/README.md) | `python3 scripts/export_chapter.py --chapter 39` |
| 41 | 第 41 章　智能体与工具使用 | [打开](part04-training-performance/chapter41/README.md) | `python3 scripts/export_chapter.py --chapter 41` |
| 33 | 第 33 章　超越单节点的并行 | [打开](part05-optimization-math/chapter33/README.md) | `python3 scripts/export_chapter.py --chapter 33` |
| 34 | 第 34 章　微调 | [打开](part05-optimization-math/chapter34/README.md) | `python3 scripts/export_chapter.py --chapter 34` |
| 35 | 第 35 章　偏好优化与强化学习 | [打开](part05-optimization-math/chapter35/README.md) | `python3 scripts/export_chapter.py --chapter 35` |
| 36 | 第 36 章　蒸馏与推理 | [打开](part06-probability-statistics/chapter36/README.md) | `python3 scripts/export_chapter.py --chapter 36` |
| 37 | 第 37 章　模型压缩 | [打开](part06-probability-statistics/chapter37/README.md) | `python3 scripts/export_chapter.py --chapter 37` |
| 56 | 第 56 章　推荐系统 | [打开](part06-probability-statistics/chapter56/README.md) | `python3 scripts/export_chapter.py --chapter 56` |
| 57 | 第 57 章　现代推荐、排序与生成式检索 | [打开](part07-structured-inference/chapter57/README.md) | `python3 scripts/export_chapter.py --chapter 57` |
| 40 | 第 40 章　进阶架构 | [打开](part07-structured-inference/chapter40/README.md) | `python3 scripts/export_chapter.py --chapter 40` |
| 54 | 第 54 章　图神经网络与关系学习 | [打开](part07-structured-inference/chapter54/README.md) | `python3 scripts/export_chapter.py --chapter 54` |
| 14 | 第 14 章　计算性能 | [打开](part08-reinforcement-control/chapter14/README.md) | `python3 scripts/export_chapter.py --chapter 14` |
| 15 | 第 15 章　深度学习工具 | [打开](part08-reinforcement-control/chapter15/README.md) | `python3 scripts/export_chapter.py --chapter 15` |
| 18 | 第 18 章　微积分与自动微分 | [打开](part09-language-models/chapter18/README.md) | `python3 scripts/export_chapter.py --chapter 18` |
| 19 | 第 19 章　优化 | [打开](part09-language-models/chapter19/README.md) | `python3 scripts/export_chapter.py --chapter 19` |
| 20 | 第 20 章　概率与统计学习 | [打开](part09-language-models/chapter20/README.md) | `python3 scripts/export_chapter.py --chapter 20` |
| 21 | 第 21 章　信息论与散度 | [打开](part09-language-models/chapter21/README.md) | `python3 scripts/export_chapter.py --chapter 21` |
| 22 | 第 22 章　深度网络的表达、优化与泛化 | [打开](part10-hardware-parallel/chapter22/README.md) | `python3 scripts/export_chapter.py --chapter 22` |
| 23 | 第 23 章　概率图模型与结构化推断 | [打开](part10-hardware-parallel/chapter23/README.md) | `python3 scripts/export_chapter.py --chapter 23` |
| 24 | 第 24 章　高斯过程 | [打开](part11-preference-verification/chapter24/README.md) | `python3 scripts/export_chapter.py --chapter 24` |
| 25 | 第 25 章　预测不确定性与风险决策 | [打开](part11-preference-verification/chapter25/README.md) | `python3 scripts/export_chapter.py --chapter 25` |
| 26 | 第 26 章　强化学习 | [打开](part11-preference-verification/chapter26/README.md) | `python3 scripts/export_chapter.py --chapter 26` |
| 28 | 第 28 章　使用预训练语言模型 | [打开](part12-compression-inference/chapter28/README.md) | `python3 scripts/export_chapter.py --chapter 28` |
| 29 | 第 29 章　编码器、嵌入与检索 | [打开](part12-compression-inference/chapter29/README.md) | `python3 scripts/export_chapter.py --chapter 29` |
| 30 | 第 30 章　语言模型的数据 | [打开](part12-compression-inference/chapter30/README.md) | `python3 scripts/export_chapter.py --chapter 30` |
| 31 | 第 31 章　预训练 | [打开](part12-compression-inference/chapter31/README.md) | `python3 scripts/export_chapter.py --chapter 31` |
| 27 | 第 27 章　深度强化学习 | [打开](part13-agents-reasoning/chapter27/README.md) | `python3 scripts/export_chapter.py --chapter 27` |
| 43 | 第 43 章　多智能体协作 | [打开](part13-agents-reasoning/chapter43/README.md) | `python3 scripts/export_chapter.py --chapter 43` |
| 44 | 第 44 章　智能体的搜索与自改进 | [打开](part13-agents-reasoning/chapter44/README.md) | `python3 scripts/export_chapter.py --chapter 44` |
| 45 | 第 45 章　智能体的评估与安全 | [打开](part13-agents-reasoning/chapter45/README.md) | `python3 scripts/export_chapter.py --chapter 45` |
| 46 | 第 46 章　数学推理、形式验证与算法发现 | [打开](part13-agents-reasoning/chapter46/README.md) | `python3 scripts/export_chapter.py --chapter 46` |
| 84 | 第 84 章　全球天气预报与地球系统建模 | [打开](part13-agents-reasoning/chapter84/README.md) | `python3 scripts/export_chapter.py --chapter 84` |
| 47 | 第 47 章　自编码器与表示学习 | [打开](part14-representation-transfer/chapter47/README.md) | `python3 scripts/export_chapter.py --chapter 47` |
| 48 | 第 48 章　自监督预训练与半监督学习 | [打开](part14-representation-transfer/chapter48/README.md) | `python3 scripts/export_chapter.py --chapter 48` |
| 49 | 第 49 章　迁移学习、领域自适应与领域泛化 | [打开](part14-representation-transfer/chapter49/README.md) | `python3 scripts/export_chapter.py --chapter 49` |
| 50 | 第 50 章　多任务、少样本与元学习 | [打开](part14-representation-transfer/chapter50/README.md) | `python3 scripts/export_chapter.py --chapter 50` |
| 51 | 第 51 章　持续学习、能力保持与数据遗忘 | [打开](part14-representation-transfer/chapter51/README.md) | `python3 scripts/export_chapter.py --chapter 51` |
| 86 | 第 86 章　隐私、联邦学习与群体公平 | [打开](part14-representation-transfer/chapter86/README.md) | `python3 scripts/export_chapter.py --chapter 86` |
| 87 | 第 87 章　从数据质量到上线后的模型维护 | [打开](part14-representation-transfer/chapter87/README.md) | `python3 scripts/export_chapter.py --chapter 87` |
| 60 | 第 60 章　动力学：微分方程与生成流 | [打开](part15-graph-recommendation/chapter60/README.md) | `python3 scripts/export_chapter.py --chapter 60` |
| 61 | 第 61 章　隐变量生成模型、可逆流与能量模型 | [打开](part15-graph-recommendation/chapter61/README.md) | `python3 scripts/export_chapter.py --chapter 61` |
| 42 | 第 42 章　检索、上下文与长期记忆 | [打开](part15-graph-recommendation/chapter42/README.md) | `python3 scripts/export_chapter.py --chapter 42` |
| 85 | 第 85 章　成像逆问题与学习重建 | [打开](part15-graph-recommendation/chapter85/README.md) | `python3 scripts/export_chapter.py --chapter 85` |
| 63 | 第 63 章　生成对抗网络 | [打开](part15-graph-recommendation/chapter63/README.md) | `python3 scripts/export_chapter.py --chapter 63` |
| 62 | 第 62 章　联想记忆、玻尔兹曼机与深度信念网络 | [打开](part15-graph-recommendation/chapter62/README.md) | `python3 scripts/export_chapter.py --chapter 62` |
| 38 | 第 38 章　高效推理 | [打开](part16-dynamics-generation/chapter38/README.md) | `python3 scripts/export_chapter.py --chapter 38` |
| 58 | 第 58 章　表格数据、不平衡分类与稀有事件 | [打开](part16-dynamics-generation/chapter58/README.md) | `python3 scripts/export_chapter.py --chapter 58` |
| 77 | 第 77 章　世界模型（二）想象、搜索与长程决策 | [打开](part16-dynamics-generation/chapter77/README.md) | `python3 scripts/export_chapter.py --chapter 77` |
| 16 | 第 16 章　超参数优化 | [打开](part16-dynamics-generation/chapter16/README.md) | `python3 scripts/export_chapter.py --chapter 16` |
| 17 | 第 17 章　线性代数 | [打开](part16-dynamics-generation/chapter17/README.md) | `python3 scripts/export_chapter.py --chapter 17` |
| 78 | 第 78 章　世界模型（三）可交互视频与模拟环境 | [打开](part16-dynamics-generation/chapter78/README.md) | `python3 scripts/export_chapter.py --chapter 78` |
| 79 | 第 79 章　具身智能与视觉语言动作模型 | [打开](part16-dynamics-generation/chapter79/README.md) | `python3 scripts/export_chapter.py --chapter 79` |
| 64 | 第 64 章　扩散模型 | [打开](part17-multimodal/chapter64/README.md) | `python3 scripts/export_chapter.py --chapter 64` |
| 66 | 第 66 章　自回归扩散与分块生成 | [打开](part17-multimodal/chapter66/README.md) | `python3 scripts/export_chapter.py --chapter 66` |
| 65 | 第 65 章　图像与声音的自回归生成 | [打开](part17-multimodal/chapter65/README.md) | `python3 scripts/export_chapter.py --chapter 65` |
| 67 | 第 67 章　现代目标检测与可提示分割 | [打开](part17-multimodal/chapter67/README.md) | `python3 scripts/export_chapter.py --chapter 67` |
| 68 | 第 68 章　三维视觉与神经渲染 | [打开](part17-multimodal/chapter68/README.md) | `python3 scripts/export_chapter.py --chapter 68` |
| 69 | 第 69 章　视频理解与视频生成 | [打开](part17-multimodal/chapter69/README.md) | `python3 scripts/export_chapter.py --chapter 69` |
| 52 | 第 52 章　神经机器翻译与多语学习 | [打开](part18-interpretability-failure/chapter52/README.md) | `python3 scripts/export_chapter.py --chapter 52` |
| 59 | 第 59 章　时间序列预测、插补与异常检测 | [打开](part18-interpretability-failure/chapter59/README.md) | `python3 scripts/export_chapter.py --chapter 59` |
| 53 | 第 53 章　结构化预测与信息抽取 | [打开](part18-interpretability-failure/chapter53/README.md) | `python3 scripts/export_chapter.py --chapter 53` |
| 70 | 第 70 章　语音识别、音频表示与合成 | [打开](part19-world-models-embodied/chapter70/README.md) | `python3 scripts/export_chapter.py --chapter 70` |
| 71 | 第 71 章　视觉语言模型与跨模态对齐 | [打开](part19-world-models-embodied/chapter71/README.md) | `python3 scripts/export_chapter.py --chapter 71` |
| 72 | 第 72 章　多模态融合、生成与交互 | [打开](part19-world-models-embodied/chapter72/README.md) | `python3 scripts/export_chapter.py --chapter 72` |
| 73 | 第 73 章　可解释性、特征归因与机制分析 | [打开](part19-world-models-embodied/chapter73/README.md) | `python3 scripts/export_chapter.py --chapter 73` |
| 83 | 第 83 章　AlphaFold 与蛋白质结构预测 | [打开](part19-world-models-embodied/chapter83/README.md) | `python3 scripts/export_chapter.py --chapter 83` |
| 74 | 第 74 章　因果推断与因果表示学习 | [打开](part20-science/chapter74/README.md) | `python3 scripts/export_chapter.py --chapter 74` |
| 75 | 第 75 章　对抗鲁棒性与模型失效分析 | [打开](part20-science/chapter75/README.md) | `python3 scripts/export_chapter.py --chapter 75` |
| 80 | 第 80 章　从 AlphaGo 到隐藏信息博弈 | [打开](part20-science/chapter80/README.md) | `python3 scripts/export_chapter.py --chapter 80` |
| 81 | 第 81 章　科学机器学习与神经算子 | [打开](part20-science/chapter81/README.md) | `python3 scripts/export_chapter.py --chapter 81` |
| 82 | 第 82 章　分子与材料的几何表示学习 | [打开](part20-science/chapter82/README.md) | `python3 scripts/export_chapter.py --chapter 82` |
| 55 | 第 55 章　几何深度学习与等变网络 | [打开](part21-privacy-fairness/chapter55/README.md) | `python3 scripts/export_chapter.py --chapter 55` |
| 76 | 第 76 章　世界模型（一）从观测学习潜在动力学 | [打开](part21-privacy-fairness/chapter76/README.md) | `python3 scripts/export_chapter.py --chapter 76` |

> 提示：打包脚本会解析 `docs/contents.md` 获取每章包含的文件列表；若新增或调整章节结构，请同步修改目录。
