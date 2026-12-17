<div align="center">

# 动手学深度学习：拓展与前沿

### Dive into Deep Learning · Extended Edition

中文版 · PyTorch · 第二版基础增订

**21 篇 · 87 章 · 807 节 · 9,203 页**

[📖 在线阅读](https://siitw.github.io/d2l-extended/)　|　[📥 PDF 下载](https://github.com/SIITW/d2l-extended/releases)　|　[📚 完整目录](docs/contents.md)　|　[🧭 学习路线](docs/learning-paths.md)　|　[🐛 提交勘误](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)　|　[English Edition](docs/en/index.md)

</div>

![《动手学深度学习：拓展与前沿》横向封面 Banner](assets/banner/banner.png)

<p align="center"><sub>非官方中文增订版 · 改编自 smolix/d2l-neu 与《动手学深度学习》第二版 · 教材许可 CC BY-SA 4.0 · v1.0.0</sub></p>

### 关于本书

本书以 Alexander J. Smola 的《Dive into Deep Learning》第二版（PyTorch 分支 2026.11.26 英文稿）为基础，对深度学习的数学基础、经典模型、现代架构与前沿研究进行了系统性的中文翻译、整理和扩充；第 21、22 章译自作者仓库 smolix/d2l-neu 的开发稿。

从线性回归与自动微分出发，逐步深入大语言模型、生成式人工智能、智能体、世界模型、具身智能以及科学机器学习。

> **非官方中文增订版**：本书并非 D2L.ai 或原著作者、课程团队的官方出版物。增订内容由编者负责，未由原著作者或课程团队审定（见 `latex/textbook/guide.tex` 与 `latex/course/front.tex`）。

### 本书特色

- 📐 **数学基础**　从线性代数、概率统计到优化理论与信息论；15 个数学专题穿插在分类、初始化、分词、优化、注意力、生成与检索等问题首次得到系统讨论的位置。
- 🧠 **现代架构**　Transformer、MoE、状态空间模型与循环 Transformer。
- 🚀 **大模型系统**　分布式训练、模型压缩、高效推理与推理服务。
- 🤖 **智能体**　工具调用、长期记忆、多智能体协作与自我改进。
- 🌍 **前沿研究**　世界模型、自回归扩散、具身智能与多模态学习。
- 🧬 **科学智能**　AlphaFold、分子表示学习、神经算子与气象预测。

### 内容规模

| 内容 | 数量 |
|---|---:|
| 篇 | 21 |
| 章 | 87 |
| 节 | 807 |
| 页 | 9,203 |
| 编号公式 | 4,161 |
| 插图 | 2,026 |
| 表格 | 559 |
| 数学专题 | 15 |

> 统计口径（实测，非沿用方案数字）：
> - **篇 / 章 / 节 / 数学专题**：由 `latex/` 源码统计并与 `latex/course/metadata/sections.tsv` 逐条核对——21 个 `\CoursePart`、87 个 `\CourseStart`（对应 87 个 `\chapter{{...}}`）、807 节 = 682 个正文 `\section{{...}}` + 15 个数学专题下的 125 个 `\subsection{{...}}`。
> - **页**：`pdfinfo` 读取的中文版 PDF 总页数（9,203）。
> - **插图 / 表格**：按 PDF 中带编号的题注去重统计。插图 2,026 个；表格编号 559 个（题注行共出现 560 行，其中 1 行为正文对表 7.1 的引用）。
> - **编号公式**：按 PDF 右边界处的公式编号去重统计，共 4,161 个。

### 发布物与下载

第一版发行号 `v1.0.0`。本书已公开在 GitHub 仓库 [SIITW/d2l-extended](https://github.com/SIITW/d2l-extended)；发布物（中文版 PDF 与完整 LaTeX 工程压缩包）见该仓库的 [GitHub Releases](https://github.com/SIITW/d2l-extended/releases)（原始 LaTeX 源码不进入 Git 仓库）。

| 文件 | 内容 | 大小 |
|---|---|---:|
| `D2L-Extended-v1.0.0-zh.pdf` | 中文版 PDF（9,203 页） | 151.3 MiB |
| `D2L-Extended-v1.0.0-LaTeX.zip` | 完整 LaTeX 工程压缩包（11,219 个文件） | 197.4 MiB |
| `SHA256SUMS` | 上述两个文件的 SHA-256 校验和 | — |

本地副本位于 `releases/v1.0.0/`（大文件不纳入 Git，已写入 `.gitignore`；随仓库发布的只有 `releases/README.md` 与校验和 `SHA256SUMS`）。校验方式：

```bash
cd releases/v1.0.0 && shasum -a 256 -c SHA256SUMS
```

### 在线阅读

**87 章 Markdown 正文已经生成**，可直接在 GitHub 上阅读：

- [docs/index.md](docs/index.md)：文档入口与章节目录；
- [docs/contents.md](docs/contents.md)：**21 篇 / 87 章 / 807 节** 完整目录，每一条都链接到对应的 Markdown 文件；
- [docs/part01-foundations/chapter01/README.md](docs/part01-foundations/chapter01/README.md)：章首页示例（每章一个目录，含 `README.md` 章首页与逐单元 Markdown）。

正文中的公式使用 MathJax，TikZ 架构图是 SVG 矢量图，原书插图是 WebP，交叉引用与参考文献可点击跳转，习题解答收进可折叠区块。转换脚本在 [`scripts/`](scripts/)，用法见 [scripts/README.md](scripts/README.md)，本次转换的规模与降级清单见 [scripts/CONVERSION_REPORT.md](scripts/CONVERSION_REPORT.md)。

**在线阅读站点**：<https://siitw.github.io/d2l-extended/>（MkDocs Material + GitHub Pages），支持按 21 篇 / 87 章 / 807 节导航、全文搜索、深浅色模式、MathJax 公式渲染、代码高亮、TikZ SVG 与 WebP 插图、章节间上一页 / 下一页。站点配置见 [`mkdocs.yml`](mkdocs.yml)，部署工作流见 [`.github/workflows/deploy-docs.yml`](.github/workflows/deploy-docs.yml)。

### 第四阶段：英文版、Notebook 与导读资源

- **英文阅读版**（[docs/en/index.md](docs/en/index.md)）：由上游 `smolix/d2l-neu` 英文阅读版转换的 402 页（7 个 release 篇 + staging 语言模型开发稿），含英文目录与英文参考文献；**不包含**中文增订章节的翻译。
- **配套 Notebook**（[notebooks/README.md](notebooks/README.md)）：87 章各一个 `.ipynb`（共 4,920 个代码单元、12,066 个 Markdown 单元），由中文正文代码块自动抽取，**尚未执行**；958 个代码单元是依赖上下文的片段，不能单独通过语法解析。生成脚本 `scripts/build_notebooks.py`，检查脚本 `scripts/check_notebooks.py`。
- **按研究方向划分的学习路线**（[docs/learning-paths.md](docs/learning-paths.md)）：7 条路线（大模型全栈、视觉与多模态、强化学习/世界模型/具身、大模型系统、数学理论、科学智能、可信与上线维护），附 Mermaid 阶段流程图。
- **知识图谱与先修关系**（[docs/knowledge-graph.md](docs/knowledge-graph.md)）：87 章、201 条推荐先修边的 Mermaid 图与逐章先修/后继表；数据见 [references/knowledge-graph.json](references/knowledge-graph.json)。
- **模型架构图索引**（[docs/architecture-index.md](docs/architecture-index.md)）：按题注关键词从 1,459 幅 TikZ 图中抽取的架构/结构/流程图片索引。
- **经典论文与章节对应表**（[docs/classic-papers.md](docs/classic-papers.md)）：613 篇（项）经典论文/代表性工作与全部 87 章的对应表；数据见 [references/classic-papers.json](references/classic-papers.json)。
- **数学公式速查**（[docs/math-cheatsheet.md](docs/math-cheatsheet.md)）：线性代数、微积分与自动微分、优化、概率统计、信息论、深度学习核心公式与复杂度速查。
- **章节独立下载**（[docs/downloads.md](docs/downloads.md)）：`python3 scripts/export_chapter.py --chapter N` 或 `--all` 生成 `dist/chapters/d2l-extended-chapterNN.zip`（含本章 Markdown 与引用图片，ZIP 不纳入 Git）。
- **社区勘误与版本记录**（[docs/errata.md](docs/errata.md)）：勘误提交入口、处理流程、已知转换遗留（830 处交叉引用降级、347 处页码标记丢弃等）与版本记录。
- **中英文切换**：在线阅读站点导航顶部有「导读与工具」与「English Edition」分组；英文首页有返回中文版的链接，中文首页有进入英文版的入口。

### 仓库结构

```text
d2l-extended/
├── README.md / README.en.md      # 中英文首页
├── LICENSE                       # CC BY-SA 4.0 许可证全文
├── NOTICE.md                     # 上游署名、修改说明与第三方材料待核查事项
├── CITATION.cff                  # 引用元数据
├── CONTRIBUTING.md / CHANGELOG.md
├── .gitignore
├── mkdocs.yml                    # MkDocs Material 在线站点配置（导航由 docs/contents.md 生成）
├── requirements.txt              # 站点构建依赖（mkdocs-material、jieba）
├── docs/                         # GitHub 在线阅读：87 章 Markdown 正文
│   ├── index.md                  # 文档入口
│   ├── contents.md               # 21 篇 / 87 章 / 807 节完整目录
│   ├── references.md             # 参考文献
│   ├── learning-paths.md / knowledge-graph.md / architecture-index.md
│   ├── classic-papers.md / math-cheatsheet.md / errata.md / downloads.md
│   ├── en/                       # 英文阅读版（402 页 + index/contents/references/nav.json）
│   ├── javascripts/              # MathJax 与 Mermaid 配置
│   ├── stylesheets/              # 在线站点补充样式
│   └── part01-foundations/ …     # 21 篇；每章一个目录（README.md + 逐单元 Markdown）
├── assets/
│   ├── banner/                   # 横向封面 Banner（1600×480 PNG/WebP）
│   ├── cover/                    # 竖版封面缩略图（1050×1500 PNG）
│   ├── figures/                  # 原书插图（WebP，由 LaTeX 源码转换）
│   ├── tikz/                     # TikZ 架构图（SVG，由 LaTeX 源码编译）
│   └── en/img/                   # 英文阅读版引用的图片（620 张）
├── code/                         # 教材配套代码（占位说明）
├── notebooks/                    # 87 章 Jupyter Notebook（自动生成、未执行）+ 索引 README.md
├── references/                   # knowledge-graph.json / learning-paths.json / classic-papers.json
├── scripts/                      # 转换、英文版/Notebook/导读生成、章节打包脚本与 MkDocs 钩子
├── releases/                     # 本地离线发布物 v1.0.0（不纳入 Git）
└── .github/
    ├── ISSUE_TEMPLATE/           # 勘误 Issue 表单
    ├── PULL_REQUEST_TEMPLATE.md
    └── workflows/                # GitHub Actions：MkDocs 构建并部署 GitHub Pages
```

> 原始 LaTeX 工程**不纳入本仓库**：完整工程（11,219 个文件）随 `D2L-Extended-v1.0.0-LaTeX.zip` 放在 GitHub Releases。`docs/` 正文与 `assets/figures/`、`assets/tikz/` 由 `scripts/convert_latex_to_md.py` 从该工程生成；第四阶段的 `docs/en/`、`notebooks/`、导读页面与 `references/*.json` 分别由 `scripts/build_en_docs.py`、`scripts/build_notebooks.py`、`scripts/build_guides.py` 生成。发现错误请提交勘误 Issue 或修改对应 Markdown/脚本。

### 本地构建 LaTeX

LaTeX 工程随 `D2L-Extended-v1.0.0-LaTeX.zip` 发布（不在本仓库内），解压后请先按其中的 `README.md` 检查环境。在解压目录中使用简短且不含 TeX 特殊符号的路径：

```bash
cd latex
bash tools/build.sh full     # 输出 build/main.pdf；完整流程调用 XeLaTeX、Biber 与 Python 交叉引用检查
```

需要 Linux、完整 TeX Live 2026 与配套 Biber、Python 3.12、Bash；全书编译耗时较长，无需联网、GPU 或外部数据集（详见 `latex/README.md`）。

### 署名与许可

**非官方中文增订版声明**：本书是非官方中文增订版，改编自 smolix/d2l-neu 及《动手学深度学习》（Dive into Deep Learning）第二版。以下署名核对自 `latex/` 源码（封面、扉页、卷首说明及 PDF 元数据）：

| 身份 | 署名（以源码为准） |
|---|---|
| 原著作者 | Alexander J. Smola |
| 第一版作者 | Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola |
| 中文译编与增订 | Xianyu Wang & Chatgpt6.3 Astra |
| AI 辅助译写与校对 | Chatgpt6.3 Astra（封面、扉页、PDF 元数据）；Codex（卷首说明） |
| 原始项目 | smolix/d2l-neu（第 21、22 章译自其 e1227f2 版） |
| 教材许可 | CC BY-SA 4.0 |

核对说明：

- 源码封面 `latex/cover/cover.tex` 与入口 `latex/main.tex` 均署「中文译编与拓展 / 中文译编与增订 Xianyu Wang & Chatgpt6.3 Astra」，PDF 元数据作者为「Alexander J. Smola 原著，Xianyu Wang & Chatgpt6.3 Astra 中文译编与拓展」。
- 卷首「版本与编写说明」（`latex/course/front.tex`）与 `latex/textbook/guide.tex` 写明九章及新增章节、数学专题和补充讲解由 **Codex** 编写；`latex/source-version.tex` 的扉页说明署「中文译编 Codex」。
- 源码中没有单独的「ChatGPT」字样；方案第六节表格里的「AI 辅助译写与校对：ChatGPT」与源码不一致，本仓库按实际源码记录为 Chatgpt6.3 Astra / Codex。
- 课件随附的上游许可副本为 `latex/metadata/upstream-d2l-neu-LICENSE.txt`（CC BY-SA 4.0 全文，即本仓库 `LICENSE` 的来源）。

许可与修改声明见 [NOTICE.md](NOTICE.md)，许可证全文见 [LICENSE](LICENSE)。

**遗留待核查事项**：原书插图与 PDF、第三方论文插图、字体、代码片段以及数学专题参考的「科学空间」文章等第三方材料的授权范围，上游 CC BY-SA 4.0 不能自动覆盖，仍需在公开发布前单独逐项核查。本轮**未完成、也未声称完成**该核查，详见 [NOTICE.md](NOTICE.md)。

### 参与贡献

欢迎提交勘误与改进建议：请使用 [勘误 Issue 模板](.github/ISSUE_TEMPLATE/erratum.yml)，并先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [社区勘误与版本记录](docs/errata.md)。原始 LaTeX 源码不随本仓库分发；`docs/` 下的 Markdown 与站点资源是公开维护版本，`scripts/` 中的脚本负责生成与校验。
