# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 计划中

- 第二阶段：87 章正文转换为 GitHub Markdown（保留公式、图片、交叉引用）。
- 第三阶段：MkDocs Material + GitHub Pages 在线阅读网站、搜索、学习路线与知识图谱。
- 第四阶段：英文版与配套 Notebook；逐项核查第三方材料授权（见 `NOTICE.md`）。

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
