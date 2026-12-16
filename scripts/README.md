# scripts/ — 构建与格式转换

本目录存放本书的自动化脚本。核心工具是 **LaTeX → GitHub Markdown 转换器**：

`scripts/convert_latex_to_md.py`

它把 `latex/` 下的 LaTeX 工程读成适合 GitHub 直接阅读的 Markdown：公式转 MathJax、
TikZ 架构图转 SVG 矢量图、原书插图转 WebP、表格转 Markdown 管道表、代码转带语言标识的
代码块、交叉引用与参考文献转可点击链接、习题解答收进 `<details>` 折叠区块。

## 唯一维护来源

> **`latex/` 是本书正文的唯一维护来源。**
> `docs/` 下的 Markdown、`docs/contents.md`、`docs/index.md`、`docs/references.md`
> 与 `assets/figures/`、`assets/tikz/` 全部由脚本生成，**不要手工编辑**；
> 手工改动会在下次转换时被覆盖。修改正文请改 `latex/` 下的源文件，然后重跑本脚本。

## 环境依赖

| 工具 | 用途 | 必需 |
|---|---|---|
| Python 3.9+ | 解析与转换管线 | 是 |
| [pandoc](https://pandoc.org/) 3.x | LaTeX → Markdown 正文转换 | 是 |
| [Pillow](https://pillow.readthedocs.io/) | 原书插图转 WebP | 是（插图阶段） |
| TeX Live 2026（XeLaTeX） | 编译 TikZ 图 | 是（TikZ 阶段） |
| poppler-utils（`pdftocairo` / `pdfinfo`） | PDF → PNG / SVG | 是（TikZ 与插图阶段） |

## 用法

在仓库根目录执行：

``bash
# 完整转换（87 章）：解析 → 编号 → TikZ → 图片 → Markdown
python3 scripts/convert_latex_to_md.py --latex-root latex --repo-root .

# 只重跑 Markdown 渲染，跳过耗时的 TikZ 与插图阶段
python3 scripts/convert_latex_to_md.py --latex-root latex --repo-root . --skip-tikz --skip-assets

# 只处理若干章，便于快速抽查
python3 scripts/convert_latex_to_md.py --latex-root latex --repo-root . --chapters 1,27,47

# 并行度（默认 4）
python3 scripts/convert_latex_to_md.py --latex-root latex --repo-root . --jobs 8
`@

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--latex-root` | `latex` | LaTeX 工程根目录（只读，不会被修改） |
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
   还原每个编号公式 / 图 / 表的编号与锚点；结果与
   `latex/course/metadata/sections.tsv` 逐条核对。
3. **tikz**　把每个 `tikzpicture` 放进 `preview` 环境单独编译成 PDF，
   再逐页转成裁剪好的 SVG，存到 `assets/tikz/chNN/`。
4. **assets**　把 `\includegraphics` 指向的原图（PDF / PNG / JPEG）
   统一转成 WebP，存到 `assets/figures/`。
5. **render**　生成章首页与逐单元 Markdown，更新目录、入口页与参考文献页，
   并写出转换报告。

## 输出结构

``text
docs/
├── index.md                       # 文档入口
├── contents.md                    # 完整目录（链接到每个单元）
├── references.md                  # 参考文献（正文引用链接到这里）
└── part01-foundations/            # 21 篇，篇名带英文短标识
    └── chapter01/                 # 87 章
        ├── README.md              # 章首页：章题、引言、本章目录
        ├── 01-01.md               # 逐单元正文
        └── 01-02.md
assets/
├── figures/                       # 原书插图（WebP）
└── tikz/                          # TikZ 架构图（SVG）
scripts/
├── convert_latex_to_md.py         # 主脚本
├── d2lmd/                         # 转换库
│   ├── texlib.py                  # LaTeX 扫描小工具
│   ├── expand.py                  # 阶段 1：展开引用与局部宏
│   ├── number.py                  # 阶段 2：编号与锚点
│   ├── convert.py                 # 阶段 5：LaTeX → Markdown
│   ├── assets.py                  # 阶段 4：插图转 WebP
│   ├── tikz.py                    # 阶段 3：TikZ 转 SVG
│   ├── bib.py                     # .bib 解析与参考文献排版
│   └── site.py                    # 标签 / 文献 / 资源的共享状态
└── CONVERSION_REPORT.md           # 最近一次转换的规模与降级清单
`@

## 转换报告

每次转换都会重写 `scripts/CONVERSION_REPORT.md`，其中列出：

- 转换规模（篇 / 章 / 单元 / 公式 / 图 / 表 / 代码块数量）；
- 所有未转换或降级项（未解析的交叉引用、缺失的图片、未能渲染的 TikZ 图、
  被丢弃的页码引用等），并给出具体条目，便于逐条回查 LaTeX 源码。

## LaTeX 构建

本书的 LaTeX 构建脚本位于 LaTeX 工程内的 `latex/tools/`（入口 `latex/tools/build.sh`），
不属于本目录；本目录只负责 Markdown 与静态资源。
