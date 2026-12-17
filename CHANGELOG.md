# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增（第四阶段：英文版、Notebook 与长期维护资源）

- 英文阅读版 `docs/en/`（402 页 + `index.md` / `contents.md` / `references.md` / `nav.json`）与 `assets/en/img/`（620 张引用图片）：由 `scripts/build_en_docs.py` 从上游 `smolix/d2l-neu` 英文阅读版转换；包含 7 个 release 篇与 staging 语言模型开发稿，**不包含**中文增订章节的翻译。
- 配套 Notebook `notebooks/`：87 章各一个 `.ipynb`（21 篇目录、4,920 个代码单元、12,066 个 Markdown 单元），由 `scripts/build_notebooks.py` 从 `docs/` 自动抽取，附 `notebooks/README.md`、`notebooks/index.json` 与结构检查脚本 `scripts/check_notebooks.py`。**尚未执行**；958 个代码单元为依赖上下文的片段。
- 导读页面（`scripts/build_guides.py` 生成）：`docs/learning-paths.md`（7 条学习路线）、`docs/knowledge-graph.md`（87 章、201 条先修边）、`docs/architecture-index.md`（TikZ 架构图索引）、`docs/classic-papers.md`（613 篇/项经典论文与章节对应表）、`docs/math-cheatsheet.md`（数学公式速查）、`docs/errata.md`（社区勘误与版本记录）、`docs/downloads.md`（章节独立下载）。
- 机器可读数据：`references/knowledge-graph.json`、`references/learning-paths.json`、`references/classic-papers.json`。
- 章节打包脚本 `scripts/export_chapter.py`：`--chapter N` / `--all` 生成 `dist/chapters/d2l-extended-chapterNN.zip`（不纳入 Git）。
- 在线阅读站点：`mkdocs.yml` 增加 Mermaid 支持（自定义 fence + `docs/javascripts/mermaid-init.js`）；`scripts/mkdocs_hooks.py` 的导航增加「导读与工具」分组与「English Edition」分组；英文版、导读页面与中英文互链接入站点。
- 文档更新：`README.md`、`README.en.md`、`docs/index.md`、`references/README.md`、`code/README.md`、`.gitignore`（忽略 `dist/`）。

### 已知限制

- 配套 Notebook 未在 CI 中执行（部分单元是片段或需 GPU/数据集）。
- 英文版是上游英文阅读版镜像，中文增订章节尚未翻译为英文。
- 经典论文表、学习路线、知识图谱与公式速查为编者整理的导读性材料；架构图索引按题注关键词筛选。
- 第三方材料授权逐项核查（见 `NOTICE.md`）仍未完成。

## [1.0.0] - 2026-12-16

首个本地整理版本（**未发布到任何远程仓库**）。

### 新增

- 仓库骨架：`README.md`、`README.en.md`、`LICENSE`、`NOTICE.md`、`CITATION.cff`、`CONTRIBUTING.md`、`CHANGELOG.md`、`.gitignore`。
- `latex/`：从交付的 `D2L-zh-signed-LaTeX.zip` 原样解压的完整 LaTeX 工程（11,219 个文件，未改动正文）。
- `docs/index.md`、`docs/contents.md`：由 LaTeX 源码抽取并与 `course/metadata/sections.tsv` 逐条核对的完整目录（21 篇 / 87 章 / 807 节 / 15 个数学专题）。
- `assets/banner/`：1600×480 横向封面 Banner（PNG/WebP）；`assets/cover/cover.png`：竖版封面缩略图（1050×1500，取 PDF 第 1 页）。
- `code/`、`notebooks/`、`references/`、`scripts/`、`assets/figures/` 占位说明。
- `.github/`：勘误 Issue 表单与 Pull Request 模板。
- `releases/v1.0.0/`（不纳入 Git）：`D2L-Extended-v1.0.0-zh.pdf`、`D2L-Extended-v1.0.0-LaTeX.zip`、`SHA256SUMS`。

### 实测规模

- 21 篇 · 87 章 · 807 节（正文节 682 + 数学专题节 125）· 9,203 页 · 编号公式 4,161 · 插图 2,026 · 表格 559 · 数学专题 15。
