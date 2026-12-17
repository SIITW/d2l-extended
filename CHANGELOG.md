# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 修复与优化（2026-12-17 全面修订）

#### P0：阻断级

- **篇—章归属重排**：按 PDF 目录与交付工程 `course/order/ch*.tex` 的 `\CourseStart` 映射，把 62/87 章移回正确的篇（816 个文件移动，4,179 处 Markdown 相对链接重写），重建 `docs/contents.md` 与 `docs/index.md` 章节目录；`scripts/convert_latex_to_md.py` 新增 `load_course_order()` 修正根因；配套生成 `scripts/part-map.json`（唯一映射表）。
- **旧 URL 重定向**：`scripts/mkdocs_hooks.py` 在构建后按 `scripts/legacy_paths.json` 为 816 个旧地址写出 HTML 跳转页（含 canonical 与 meta refresh），旧链接不失效。
- **MkDocs 站点公式转义**：构建钩子仅在数学片段内把双反斜杠转义的标点（逗号间距、范数竖线、负间距、分号间距，以及花括号/百分号/井号/下划线，含三反斜杠形式）还原为单反斜杠，使 MathJax 正确排版；构建后扫描 190,887 个数学片段，残留 0 处（原报告 5,233 处 / 86 章）；代码块内的双反斜杠字面量不受影响。
- **启用勘误入口**：仓库 Issues 已启用，创建 `erratum` 标签，Issue 模板 `.github/ISSUE_TEMPLATE/erratum.yml` 可用。

#### P1：正确性与阅读质量

- **longtable 修复**：5 个退化为 LaTeX 源文本的 longtable（64-03、64-02、18-05、56 章首页、26-10）按交付工程表格逐项转为 GFM 管道表；全库 longtable 残留 0。
- **Mermaid 修复**：删除与 Material 内置集成冲突的 `mermaid@10` CDN 与 `docs/javascripts/mermaid-init.js`；学习路线 7 张 Mermaid 图改为 `flowchart TB`，在 688px 宽下可读；站点补充 `.mermaid` 样式。
- **`\allowbreak` 清理**：修复 30 处被拆断的行内代码标识符（如 `num_episodes`、`linear_schedule`、`scipy.sparse.csr_matrix`）；26-05 的 gym.make 示例从乱码引用块恢复为 Python 代码块。
- **纯文本转义残留**：修正 `docs/references.md` 的变音符（Üstün、Über、Patiño、Goulão、Équations、Sankhyā）；清理正文可见的 `\%`、`\&`、孤立续行反斜杠与「图内：」残留（统一为 `**图内**：`）；34-03 的 ChatML 特殊 token 改为行内代码；26-02 的 `<` 改为 HTML 实体；`docs/javascripts/mathjax.js` 的 `processHtmlClass` 增加 `md-ellipsis`，导航中的公式标题可由 MathJax 处理。
- **v1.0.0 Release/tag 修正**：`v1.0.0` 标签重新指向本版收尾的 `main` 提交并更新 Release 说明（PDF 资产未改动，SHA-256 仍为 `SHA256SUMS` 中的值）；Release 源码归档不再包含已撤除的英文阅读版。

#### P2：文档、元数据与工程卫生

- **章号与专题编号**：README/NOTICE 的旧章号统一为第 31、32 章（译自 d2l-neu）与第 33–41 章（据开发稿编写）；数学专题编号更新为 3A、4A、9A、10A、11A、11B、12A、13A、19A、21A、29A、42A、63A、64A、64B，并注明以本版成书章号为准。
- **`latex/` 路径表述**：NOTICE、CHANGELOG、`erratum.yml`、`docs/index.md` 等改为说明交付的 LaTeX 工程不随仓库分发；CHANGELOG 的 1.0.0 历史条目已更正为真实情况（仓库历史中从未包含 `latex/`）；重写 `.github/ISSUE_TEMPLATE/README.md`；更新文档建设进度表。
- **仓库元数据**：仓库 description 改为本版中文增订说明并设置 topics；`LICENSE` 替换为 Creative Commons 官方 CC BY-SA 4.0 legalcode 全文；`main` 分支启用保护（要求 `Build and audit MkDocs site` 状态检查，禁止强推与删除）；删除 fork 继承的无关分支与 tags（保留 `v1.0.0`）。
- **站点/工程卫生**：`scripts/mkdocs_hooks.py` 构建后以 UTF-8 直写搜索索引（原始体积 66.6 MB → 39.6 MB，gzip 13.4 MB → 11.9 MB；条目与内容不变）；新增 `docs/robots.txt`（指向 sitemap）；删除 17 个未引用的插图资源，README 封面同时提供 WebP；`scripts/export_chapter.py` 在输出目录位于仓库外时打印绝对路径；新增 `scripts/audit_content.py` 与 `scripts/audit_site.py`，CI 改为 `mkdocs build --strict` 并运行两项审计与 `scripts/check_notebooks.py`。
- **代码围栏与 Notebook**：把 211 处实为 Python 的 `text` 围栏改为 `python`（并更新 `scripts/d2lmd/convert.py` 的语言启发式），重新生成 `notebooks/`：87 个 Notebook、**5,131** 个代码单元（原 4,920）、12,066 个 Markdown 单元、958 个语法告警（不变）；同步更新 README/文档/CHANGELOG/errata 中的计数。
- **覆盖范围声明**：README、`docs/index.md`、`docs/contents.md`、`docs/errata.md` 明确在线版与 `docs/` 只覆盖 87 章正文，不含 PDF 卷首（版本与编写说明、课程版使用说明）、安装、符号表、导论及后置附录与索引（约第 8,683–9,203 页）。

### 新增（第四阶段：Notebook 与长期维护资源）

- 配套 Notebook `notebooks/`：87 章各一个 `.ipynb`（21 篇目录），由 `scripts/build_notebooks.py` 从 `docs/` 自动抽取，附 `notebooks/README.md`、`notebooks/index.json` 与结构检查脚本 `scripts/check_notebooks.py`。**尚未执行**；部分代码单元为依赖上下文的片段。
- 导读页面（`scripts/build_guides.py` 生成）：`docs/learning-paths.md`（7 条学习路线）、`docs/knowledge-graph.md`（87 章、201 条先修边）、`docs/architecture-index.md`（TikZ 架构图索引）、`docs/classic-papers.md`（613 篇/项经典论文与章节对应表）、`docs/math-cheatsheet.md`（数学公式速查）、`docs/errata.md`（社区勘误与版本记录）、`docs/downloads.md`（章节独立下载）。
- 机器可读数据：`references/knowledge-graph.json`、`references/learning-paths.json`、`references/classic-papers.json`。
- 章节打包脚本 `scripts/export_chapter.py`：`--chapter N` / `--all` 生成 `dist/chapters/d2l-extended-chapterNN.zip`（不纳入 Git）。
- 在线阅读站点：`mkdocs.yml` 支持 Mermaid（Material 内置）；`scripts/mkdocs_hooks.py` 的导航增加「导读与工具」分组。

### 移除

- 撤除第四阶段加入的英文阅读版：`docs/en/`（402 页 + `nav.json`）、`assets/en/img/`（620 张图片）、`scripts/build_en_docs.py`、`README.en.md`，以及站点导航中的「English Edition」分组与各处英文版链接/说明；在线阅读站只保留中文增订版与配套导读资源。

### 已知限制

- 配套 Notebook 未在 CI 中执行（部分单元是片段或需 GPU/数据集）。
- 经典论文表、学习路线、知识图谱与公式速查为编者整理的导读性材料；架构图索引按题注关键词筛选。
- 第三方材料授权逐项核查（见 `NOTICE.md`）仍未完成。
- 在线版只覆盖 87 章正文，PDF 卷首与后置附录/索引未纳入。

## [1.0.0] - 2026-12-16

首个发行版本（2026-12-16 整理，作为 v1.0.0 GitHub Release 发布）。

### 新增

- 仓库骨架：`README.md`、`LICENSE`、`NOTICE.md`、`CITATION.cff`、`CONTRIBUTING.md`、`CHANGELOG.md`、`.gitignore`。
- **原始 LaTeX 工程（不随仓库分发）**：交付的 `D2L-zh-signed-LaTeX.zip`（11,219 个文件）仅作为 Markdown 转换来源在本地使用，未纳入 Git 历史，也不随 GitHub Releases 分发。
- `docs/index.md`、`docs/contents.md`：由 LaTeX 源码抽取并与 `course/metadata/sections.tsv` 逐条核对的完整目录（21 篇 / 87 章 / 807 节 / 15 个数学专题）。
- `assets/banner/`：1600×480 横向封面 Banner（PNG/WebP）；`assets/cover/cover.png`：竖版封面缩略图（1050×1500，取 PDF 第 1 页）。
- `code/`、`notebooks/`、`references/`、`scripts/`、`assets/figures/` 占位说明。
- `.github/`：勘误 Issue 表单与 Pull Request 模板。
- `releases/v1.0.0/`（不纳入 Git）：`D2L-Extended-v1.0.0-zh.pdf` 与 `SHA256SUMS`（LaTeX 工程压缩包仅本地留存，不公开发布）。

### 实测规模

- 21 篇 · 87 章 · 807 节（正文节 682 + 数学专题节 125）· 9,203 页 · 编号公式 4,161 · 插图 2,026 · 表格 559 · 数学专题 15。
