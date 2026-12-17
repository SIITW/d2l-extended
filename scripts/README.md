# scripts/ — 构建、生成与校验脚本

本目录存放本书的自动化脚本。核心工具是 **LaTeX → GitHub Markdown 转换器**：

`scripts/convert_latex_to_md.py`

它把**交付的 LaTeX 工程**（只读输入，**不随本仓库或 Releases 分发**）读成适合 GitHub 直接阅读的 Markdown：公式转 MathJax、
TikZ 架构图转 SVG 矢量图、原书插图转 WebP、表格转 Markdown 管道表、代码转带语言标识的
代码块、交叉引用与参考文献转可点击链接、习题解答收进 `<details>` 折叠区块。

## 维护来源

> **公开仓库以 `docs/` 下的 Markdown 与 `assets/` 下的资源为维护版本。**
> 原始 LaTeX 工程是转换输入，不在本仓库内；`docs/` 的章节目录（`docs/contents.md`）、入口页（`docs/index.md`）
> 与 `docs/references.md` 由转换脚本生成后随仓库维护；导读页面（`docs/learning-paths.md` 等）、
> `notebooks/` 与 `references/*.json` 分别由 `scripts/build_guides.py`、`scripts/build_notebooks.py` 生成。
> 修改正文时请直接改 `docs/` 下对应 Markdown，并同步修改生成规则/脚本，避免下次重新转换时回退。

## 环境依赖

| 工具 | 用途 | 必需 |
|---|---|---|
| Python 3.9+ | 解析、生成与审计脚本 | 是 |
| [pandoc](https://pandoc.org/) 3.x | LaTeX → Markdown 正文转换（仅重跑转换时需要） | 是 |
| [Pillow](https://pillow.readthedocs.io/) | 原书插图转 WebP（仅重跑转换时需要） | 是（插图阶段） |
| TeX Live 2026（XeLaTeX） | 编译 TikZ 图（仅重跑转换时需要） | 是（TikZ 阶段） |
| poppler-utils（`pdftocairo` / `pdfinfo`） | PDF → PNG / SVG（仅重跑转换时需要） | 是（TikZ 与插图阶段） |

站点构建与校验另需 `requirements.txt` 中的 `mkdocs-material`（含 `jieba`）。

## 用法

在仓库根目录执行：

```bash
# 完整转换（87 章；需本地有 LaTeX 工程）：解析 → 编号 → TikZ → 图片 → Markdown
python3 scripts/convert_latex_to_md.py --latex-root /path/to/latex --repo-root .

# 只重跑 Markdown 渲染，跳过耗时的 TikZ 与插图阶段
python3 scripts/convert_latex_to_md.py --latex-root /path/to/latex --repo-root . --skip-tikz --skip-assets

# 只处理若干章，便于快速抽查
python3 scripts/convert_latex_to_md.py --latex-root /path/to/latex --repo-root . --chapters 1,27,47

# 并行度（默认 4）
python3 scripts/convert_latex_to_md.py --latex-root /path/to/latex --repo-root . --jobs 8
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--latex-root` | `latex` | 外部 LaTeX 工程根目录（只读，不会被修改） |
| `--repo-root` | `.` | 仓库根目录，`docs/` 与 `assets/` 写到这里 |
| `--jobs` | `4` | Markdown 渲染的进程数 |
| `--work-dir` | `.d2lmd-work` | TikZ 编译的中间文件目录 |
| `--skip-tikz` | 关 | 跳过 TikZ → SVG |
| `--skip-assets` | 关 | 跳过插图 → WebP |
| `--chapters` | 全部 | 只处理指定章号，逗号分隔 |

## 五个阶段

脚本按顺序执行五个阶段，每个阶段都可以单独跳过：

1. **expand**　把 `\input`、`\DeepInsert` 等引用展开成一条线性的章节源码流，
   同时收集章节内的局部宏、TikZ 样式（`\tikzset`）与术语表。
2. **number**　模拟 LaTeX 计数器（章、节、公式、图、表、定理、专题编号），
   还原每个编号公式 / 图 / 表的编号与锚点；结果与交付工程的 `course/metadata/sections.tsv` 逐条核对。
3. **tikz**　把每个 `tikzpicture` 放进 `preview` 环境单独编译成 PDF，
   再逐页转成裁剪好的 SVG，存到 `assets/tikz/chNN/`。
4. **assets**　把 `\includegraphics` 指向的原图（PDF / PNG / JPEG）
   统一转成 WebP，存到 `assets/figures/`。
5. **render**　生成章首页与逐单元 Markdown，更新目录、入口页与参考文献页，
   并写出转换报告。

## 其他脚本（在仓库根目录执行）

| 脚本 | 用途 |
|---|---|
| `scripts/build_notebooks.py` | 从 `docs/` 抽取标题与 ```python 代码块，生成 `notebooks/`（87 章）与 `notebooks/index.json` |
| `scripts/check_notebooks.py` | 检查 Notebook 结构、单元来源与静态语法（不执行代码）；CI 会运行 |
| `scripts/build_guides.py` | 生成学习路线、知识图谱、架构图索引、经典论文表、公式速查、`docs/errata.md`、`docs/downloads.md` 与 `references/*.json` |
| `scripts/export_chapter.py` | `--chapter N` / `--all` 按章打包 Markdown 与引用图片为 ZIP（输出到 `dist/chapters/`，不入库） |
| `scripts/mkdocs_hooks.py` | MkDocs 钩子：由 `docs/contents.md` 生成 21 篇 / 87 章 / 807 节导航，改写资源路径与公式转义；构建后写旧 URL 跳转页并把搜索索引改为 UTF-8 直写 |
| `scripts/audit_content.py` | 内容自检：`scripts/part-map.json` 与 `docs/contents.md`/`docs/` 物理目录一致、篇内章号递增、章节链接存在、禁用文件检查、longtable / 行内代码 `\allowbreak` 残留、Notebook 索引一致等 |
| `scripts/audit_site.py` | 构建产物自检：`site/` 页面与 sitemap/robots/重定向页、站内链接与锚点、公式片段转义残留、旧 URL 重定向、搜索索引等 |

## 输出结构

```text
docs/
├── index.md                       # 文档入口
├── contents.md                    # 完整目录（21 篇 / 87 章 / 807 节）
├── references.md                  # 参考文献（正文引用链接到这里）
└── part01-foundations/            # 21 篇，篇名带英文短标识
    └── chapter01/                 # 87 章（按成书章号归属到正确篇章）
        ├── README.md              # 章首页：章题、引言、本章目录
        ├── 01-01.md               # 逐单元正文
        └── 01-02.md
assets/
├── figures/                       # 原书插图（WebP）
└── tikz/                          # TikZ 架构图（SVG）
scripts/
├── convert_latex_to_md.py         # 主转换脚本
├── d2lmd/                         # 转换库
│   ├── texlib.py                  # LaTeX 扫描小工具
│   ├── expand.py                  # 阶段 1：展开引用与局部宏
│   ├── number.py                  # 阶段 2：编号与锚点
│   ├── convert.py                 # 阶段 5：LaTeX → Markdown
│   ├── assets.py                  # 阶段 4：插图转 WebP
│   ├── tikz.py                    # 阶段 3：TikZ 转 SVG
│   ├── bib.py                     # .bib 解析与参考文献排版
│   └── site.py                    # 标签 / 文献 / 资源的共享状态
├── part-map.json                  # 篇 → 章唯一映射（由交付工程 order/ch*.tex 与 part*.tex 导出）
├── legacy_paths.json              # 2026-12-17 重排前 → 后的路径映射（生成旧 URL 重定向页）
├── CONVERSION_REPORT.md           # 最近一次转换的规模与降级清单
├── build_notebooks.py / check_notebooks.py
├── build_guides.py
├── export_chapter.py
├── mkdocs_hooks.py
└── audit_content.py / audit_site.py
```

## 转换后处理（2026-12-17 全面修订）

转换器输出在公开仓库中做过一轮系统后处理，相关规则已同步写进 `scripts/d2lmd/convert.py` 与文档：

- 仅在 MkDocs 构建时还原站点数学片段中的双反斜杠转义（`scripts/mkdocs_hooks.py`）；GitHub 端双写保持 GFM 兼容。
- `\allowbreak` 在转换时删除；`convert.py` 的 `guess_lang` 已补充对赋值/方法调用代码块与输出块（`tensor(...)`、`Linear(...)`、`Text(...)` 等）的区分，避免 Python 代码被标为 `text`。
- 5 处 longtable 已人工核对为 GFM 表格；纯文本转义残留与图题已清理。重新转换时请对照 `docs/` 中的现状。

## 转换报告

每次转换都会重写 `scripts/CONVERSION_REPORT.md`，其中列出：

- 转换规模（篇 / 章 / 单元 / 公式 / 图 / 表 / 代码块数量）；
- 所有未转换或降级项（未解析的交叉引用、缺失的图片、未能渲染的 TikZ 图、
  被丢弃的页码引用等），并给出具体条目，便于逐条回查 LaTeX 源码。

## LaTeX 构建

本书的 LaTeX 构建脚本位于交付 LaTeX 工程内的 `tools/`（入口 `tools/build.sh`），
不随本仓库分发；本目录只负责 Markdown、静态资源、Notebook、导读页面与站点校验。
