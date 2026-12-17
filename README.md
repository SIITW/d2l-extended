<div align="center">

# 动手学深度学习：拓展与前沿

### Dive into Deep Learning · Extended Edition

中文版 · PyTorch · 第二版基础增订

**21 篇 · 87 章 · 807 节 · 9,203 页**

[📖 在线阅读](https://siitw.github.io/d2l-extended/)　|　[📥 PDF 下载](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0)　|　[📚 完整目录](docs/contents.md)　|　[🧭 学习路线](docs/learning-paths.md)　|　[📦 Releases](https://github.com/SIITW/d2l-extended/releases)　|　[🐛 提交勘误](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)

</div>

<picture><source srcset="assets/banner/banner.webp" type="image/webp"><img src="assets/banner/banner.png" alt="《动手学深度学习：拓展与前沿》横向封面 Banner"></picture>

<p align="center"><sub>非官方中文增订版 · 改编自 smolix/d2l-neu 与《动手学深度学习》第二版 · 教材许可 CC BY-SA 4.0 · v1.0.0</sub></p>

### 关于本书

<img src="assets/cover/cover.png" alt="竖版封面缩略图" width="150" align="right">

本书以 Alexander J. Smola 的《Dive into Deep Learning》第二版（PyTorch 分支 2026.11.26 英文稿）为基础，对深度学习的数学基础、经典模型、现代架构与前沿研究进行了系统性的中文翻译、整理和扩充；第 31、32 章译自作者仓库 `smolix/d2l-neu` 的开发稿。

从线性回归与自动微分出发，逐步深入大语言模型、生成式人工智能、智能体、世界模型、具身智能以及科学机器学习。

> **非官方中文增订版**：本书并非 D2L.ai 或原著作者、课程团队的官方出版物。增订内容由编者负责，未由原著作者或课程团队审定。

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
> - **篇 / 章 / 节 / 数学专题**：与 `docs/contents.md`、`docs/index.md` 及原书结构核对——21 篇、87 章、807 节（682 个正文章节 + 15 个数学专题下的 125 个专题小节）。
> - **页**：中文版 PDF 总页数（9,203）。
> - **插图 / 表格**：按 PDF 中带编号的题注去重统计。插图 2,026 个；表格编号 559 个。
> - **编号公式**：按 PDF 中的公式编号去重统计，共 4,161 个。
> - 仓库内对应资源：`assets/tikz/` 有 1,459 幅 TikZ 转换的 SVG 图，`assets/figures/` 有 1,119 个 WebP 插图文件。

### 发布物与下载

第一版发行号 `v1.0.0`，已通过 [GitHub Releases](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0) 发布。Release 的 `v1.0.0` 标签已指向当前 `main` 的收尾提交（源码归档与仓库现状一致；PDF 资产未改动，校验和不变）：

| 文件 | 内容 | 大小 |
|---|---|---:|
| [`D2L-Extended-v1.0.0-zh.pdf`](https://github.com/SIITW/d2l-extended/releases/download/v1.0.0/D2L-Extended-v1.0.0-zh.pdf) | 中文版 PDF（9,203 页） | 151.3 MiB |
| [`SHA256SUMS`](https://github.com/SIITW/d2l-extended/releases/download/v1.0.0/SHA256SUMS) | PDF 的 SHA-256 校验和 | — |

校验方式（将 PDF 与 `SHA256SUMS` 下载到同一目录后执行）：

```bash
shasum -a 256 -c SHA256SUMS
```

> 原始 LaTeX 源码**不随本仓库或 GitHub Releases 分发**；大文件（`*.pdf` 等）不纳入 Git，已写入 `.gitignore`。文档与勘误以 `docs/` 下的 Markdown 为公开维护版本。

### 在线阅读

**87 章 Markdown 正文**已经生成，可直接在线阅读或离线使用：

- **在线阅读站点**：<https://siitw.github.io/d2l-extended/>（MkDocs Material + GitHub Pages），支持按 21 篇 / 87 章 / 807 节导航、全文搜索、深浅色模式、MathJax 公式渲染、代码高亮、TikZ SVG 与 WebP 插图、章节间上一页 / 下一页。站点配置见 [`mkdocs.yml`](mkdocs.yml)，部署工作流见 [`.github/workflows/deploy-docs.yml`](.github/workflows/deploy-docs.yml)。
- [docs/index.md](docs/index.md)：文档入口与章节目录；
- [docs/contents.md](docs/contents.md)：**21 篇 / 87 章 / 807 节** 完整目录，每一条都链接到对应的 Markdown 文件；
- [docs/part01-foundations/chapter01/README.md](docs/part01-foundations/chapter01/README.md)：章首页示例（每章一个目录，含 `README.md` 章首页与逐单元 Markdown）。

> **覆盖范围**：在线阅读版与 `docs/` 仅覆盖 **87 章正文**（含各章数学专题、习题与参考文献汇总 `docs/references.md`）；PDF 另有卷首「版本与编写说明」「课程版使用说明」、安装、符号表、导论，以及后置附录与索引（约第 8,683–9,203 页），这些内容不在在线版与 `docs/` 中。

正文中的公式使用 MathJax，TikZ 架构图是 SVG 矢量图，原书插图是 WebP，交叉引用与参考文献可点击跳转，习题解答收进可折叠区块。转换脚本在 [`scripts/`](scripts/)，用法见 [scripts/README.md](scripts/README.md)，最近一次转换的规模与降级清单见 [scripts/CONVERSION_REPORT.md](scripts/CONVERSION_REPORT.md)。

### 配套 Notebook 与导读资源

- **配套 Notebook**（[notebooks/README.md](notebooks/README.md)）：87 章各一个 `.ipynb`（共 5,131 个代码单元、12,066 个 Markdown 单元），由中文正文代码块自动抽取，**尚未执行**；958 个代码单元是依赖上下文的片段，不能单独通过语法解析。生成脚本 `scripts/build_notebooks.py`，检查脚本 `scripts/check_notebooks.py`。
- **按研究方向划分的学习路线**（[docs/learning-paths.md](docs/learning-paths.md)）：7 条路线（大模型全栈、视觉与多模态、强化学习/世界模型/具身、大模型系统、数学理论、科学智能、可信与上线维护），附 Mermaid 阶段流程图。
- **知识图谱与先修关系**（[docs/knowledge-graph.md](docs/knowledge-graph.md)）：87 章、201 条推荐先修边的 Mermaid 图与逐章先修/后继表；数据见 [references/knowledge-graph.json](references/knowledge-graph.json)。
- **模型架构图索引**（[docs/architecture-index.md](docs/architecture-index.md)）：按题注关键词从 1,459 幅 TikZ 图中筛选出的 280 幅架构/结构/流程图片，覆盖 77 章。
- **经典论文与章节对应表**（[docs/classic-papers.md](docs/classic-papers.md)）：613 篇（项）经典论文/代表性工作与全部 87 章的对应表；数据见 [references/classic-papers.json](references/classic-papers.json)。
- **数学公式速查**（[docs/math-cheatsheet.md](docs/math-cheatsheet.md)）：线性代数、微积分与自动微分、优化、概率统计、信息论、深度学习核心公式与复杂度速查。
- **章节独立下载**（[docs/downloads.md](docs/downloads.md)）：`python3 scripts/export_chapter.py --chapter N` 或 `--all` 生成 `dist/chapters/d2l-extended-chapterNN.zip`（含本章 Markdown 与引用图片，ZIP 不纳入 Git）。
- **社区勘误与版本记录**（[docs/errata.md](docs/errata.md)）：勘误提交入口、处理流程、已知转换遗留与版本记录。

### 仓库结构

```text
d2l-extended/
├── README.md                     # 项目首页（本文件）
├── LICENSE                       # CC BY-SA 4.0 许可证全文
├── NOTICE.md                     # 上游署名、修改说明与第三方材料待核查事项
├── CITATION.cff                  # 引用元数据
├── CONTRIBUTING.md / CHANGELOG.md
├── mkdocs.yml                    # MkDocs Material 在线站点配置（导航由 docs/contents.md 生成）
├── requirements.txt              # 站点构建依赖（mkdocs-material、jieba）
├── docs/                         # 87 章 Markdown 正文与导读页面（共 1,188 个 Markdown）
│   ├── index.md                  # 文档入口
│   ├── contents.md               # 21 篇 / 87 章 / 807 节完整目录
│   ├── references.md             # 参考文献
│   ├── learning-paths.md / knowledge-graph.md / architecture-index.md
│   ├── classic-papers.md / math-cheatsheet.md / errata.md / downloads.md
│   ├── javascripts/              # MathJax 配置（Mermaid 由 Material 内置支持）
│   ├── stylesheets/              # 在线站点补充样式
│   └── part01-foundations/ …     # 21 篇；每章一个目录（README.md + 逐单元 Markdown）
├── assets/
│   ├── banner/                   # 横向封面 Banner（1600×480 PNG/WebP）
│   ├── cover/                    # 竖版封面缩略图（1050×1500 PNG）
│   ├── figures/                  # 原书插图（WebP，1,119 个）
│   └── tikz/                     # TikZ 架构图（SVG，1,459 幅）
├── code/                         # 教材配套代码说明
├── notebooks/                    # 87 章 Jupyter Notebook（自动生成、未执行）+ README.md + index.json
├── references/                   # knowledge-graph.json / learning-paths.json / classic-papers.json
├── scripts/                      # 转换、Notebook/导读生成、章节打包脚本与 MkDocs 钩子
├── releases/                     # v1.0.0 发布说明与 SHA256SUMS（大文件不入库）
└── .github/
    ├── ISSUE_TEMPLATE/           # 勘误 Issue 表单
    ├── PULL_REQUEST_TEMPLATE.md
    └── workflows/                # GitHub Actions：MkDocs 构建并部署 GitHub Pages
```

> 原始 LaTeX 工程**不随本仓库分发**，也不在 GitHub Releases 中提供。`docs/` 正文与 `assets/figures/`、`assets/tikz/` 由 `scripts/convert_latex_to_md.py` 从该工程转换而来；`notebooks/`、导读页面与 `references/*.json` 分别由 `scripts/build_notebooks.py`、`scripts/build_guides.py` 生成。发现错误请提交勘误 Issue 或修改对应 Markdown/脚本。

### 本地预览 MkDocs

在线站点的源码即本仓库的 `docs/` 与 `assets/`。本地预览方式（CI 使用 Python 3.12）：

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 构建前把 assets/ 临时复制到 docs/assets/（docs/assets 已加入 .gitignore）
rm -rf docs/assets && cp -a assets docs/assets

mkdocs serve                       # 本地预览 http://127.0.0.1:8000/
mkdocs build --clean               # 或生成静态站点到 site/（已加入 .gitignore）
mkdocs build --strict              # CI 使用：站内坏链/锚点警告视为失败
python3 scripts/audit_content.py   # 内容与结构自检（无需构建）
python3 scripts/audit_site.py      # 构建产物自检（需先构建 site/）
```

### 转换与生成脚本

| 脚本 | 用途 |
|---|---|
| `scripts/convert_latex_to_md.py`（+`scripts/d2lmd/`） | 从原始 LaTeX 工程生成 `docs/` Markdown、`assets/figures/` WebP 与 `assets/tikz/` SVG；用法见 [scripts/README.md](scripts/README.md)，规模与降级清单见 [scripts/CONVERSION_REPORT.md](scripts/CONVERSION_REPORT.md) |
| `scripts/build_notebooks.py` / `scripts/check_notebooks.py` | 从 `docs/` 抽取生成 87 章 Notebook 并检查结构 |
| `scripts/build_guides.py` | 生成学习路线、知识图谱、架构图索引、经典论文表、公式速查、`docs/errata.md`、`docs/downloads.md` 与 `references/*.json` |
| `scripts/export_chapter.py` | `--chapter N` / `--all` 按章打包 Markdown 与引用图片为 ZIP（输出到 `dist/chapters/`） |
| `scripts/mkdocs_hooks.py` | MkDocs 钩子：由 `docs/contents.md` 生成 21 篇 / 87 章 / 807 节导航，改写资源路径与内联公式，构建后写出旧 URL 跳转页并压缩搜索索引 |
| `scripts/audit_content.py` / `scripts/audit_site.py` | 内容结构审计（篇—章映射、目录、链接、禁用文件等）与构建产物审计（锚点、重定向、robots/sitemap、公式残留等），CI 会运行 |

### 署名与许可

**非官方中文增订版声明**：本书是非官方中文增订版，改编自 smolix/d2l-neu 及《动手学深度学习》（Dive into Deep Learning）第二版。以下署名依据 PDF 封面、扉页、卷首说明及 PDF 元数据整理：

| 身份 | 署名 |
|---|---|
| 原著作者 | Alexander J. Smola |
| 第一版作者 | Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola |
| 中文译编与增订 | Xianyu Wang & Chatgpt6.3 Astra |
| AI 辅助译写与校对 | Chatgpt6.3 Astra（封面、扉页、PDF 元数据）；Codex（卷首说明） |
| 原始项目 | smolix/d2l-neu（第 31、32 章译自其 e1227f2 版） |
| 教材许可 | CC BY-SA 4.0 |

说明：

- 封面与入口均署「中文译编与拓展 / 中文译编与增订 Xianyu Wang & Chatgpt6.3 Astra」，PDF 元数据作者为「Alexander J. Smola 原著，Xianyu Wang & Chatgpt6.3 Astra 中文译编与拓展」。
- 卷首「版本与编写说明」写明九章及新增章节、数学专题和补充讲解由 **Codex** 编写。
- 上游许可副本为 CC BY-SA 4.0 全文，即本仓库 `LICENSE` 的来源。

许可与修改声明见 [NOTICE.md](NOTICE.md)，许可证全文见 [LICENSE](LICENSE)。

**遗留待核查事项**：原书插图与 PDF、第三方论文插图、字体、代码片段以及数学专题参考的「科学空间」文章等第三方材料的授权范围，上游 CC BY-SA 4.0 不能自动覆盖，仍需在公开发布后逐项核查。本轮**未完成、也未声称完成**该核查，详见 [NOTICE.md](NOTICE.md)。

### 参与贡献

欢迎提交勘误与改进建议：请使用 [勘误 Issue 模板](.github/ISSUE_TEMPLATE/erratum.yml)，并先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [社区勘误与版本记录](docs/errata.md)。原始 LaTeX 源码不随本仓库分发；`docs/` 下的 Markdown 与站点资源是公开维护版本，`scripts/` 中的脚本负责生成与校验。
