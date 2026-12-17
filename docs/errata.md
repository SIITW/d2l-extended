# 社区勘误与版本记录

本书与在线阅读站点欢迎读者提交勘误、改进建议与公式/图表/翻译的校正。本页说明**怎么报告**、
**我们怎么处理**、**目前已知的转换遗留问题**，以及各阶段的版本记录。

## 提交勘误

1. **推荐**：在 GitHub 仓库提交勘误 Issue，使用专用表单（会自动带上版本、位置、问题类型、描述、建议与依据等字段）：
   [新建勘误 Issue](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)。
2. 也可以直接在 [Issues 列表](https://github.com/SIITW/d2l-extended/issues) 中搜索是否已有人报告；若已有，请在原 Issue 下补充信息。
3. 如果您希望直接修改 Markdown：请阅读 [CONTRIBUTING.md](https://github.com/SIITW/d2l-extended/blob/main/CONTRIBUTING.md)，
   遵循要求**只改 `docs/`、`assets/`、`scripts/` 等公开内容，不要提交原始 LaTeX 源码或大 PDF**。

一份好的勘误报告通常包含：

- **版本**：在线阅读站点访问时间、仓库提交哈希，或发行版版本号（如 v1.0.0）；
- **位置**：章/节号、公式编号、图表标题、或页面的完整链接；
- **问题类型**：文字、公式、插图/表格、代码/输出、交叉引用、署名/许可等；
- **依据**：原文出处、推导步骤或可复现的链接。

## 处理流程

| 阶段 | 做什么 | 读者能看到什么 |
|---|---|---|
| 受理 | 给 Issue 打 `erratum` 标签并确认可复现 | Issue 上的标签与回复 |
| 核实 | 对照原书、论文与转换脚本判断是**内容错误**还是**转换遗留** | 核实结论与依据 |
| 修正 | 修改 `docs/` 对应 Markdown 或转换/生成脚本；若属原书内容问题同步记录 | 一个关联 Issue 的提交 |
| 发布 | 推送后 GitHub Pages 自动重新构建；重要修正记入 `CHANGELOG.md` | 站点更新与更新日志 |

> 说明：`docs/` 下的正文由第二阶段转换脚本生成，**原始 LaTeX 源码不随仓库分发**；
> 因此对正文内容的修正以 Markdown 为准，生成脚本中的规则也会同步更新，避免下次重新生成时回退。

## 已知的转换遗留与当前边界

以下是编者已经知道、暂未逐条修正的问题，欢迎以勘误 Issue 认领：

### 第二阶段（LaTeX → Markdown）

根据 [`scripts/CONVERSION_REPORT.md`](https://github.com/SIITW/d2l-extended/blob/main/scripts/CONVERSION_REPORT.md) 的统计：

- **交叉引用降级 830 处**：这些 label 不在 87 章正文范围内，链接文字保留为纯文本——其中指向前言「代码」一节的 `sec:code:` 631 处、
  版本记录 `version:` 121 处、篇标题锚点 `route:` 54 处、教材例题 `bx:` 19 处、`bibsource:` 3 处、前言章标签 `ch:` 2 处。
- **印刷页码标记 347 处**：Markdown/在线阅读版没有纸质页码，相应标记已丢弃。
- **图表与公式**：1459 幅 TikZ 图全部转换为 SVG（XML 校验全部通过），1119 幅原书插图保留为 WebP；
  GitHub 不支持的 LaTeX 命令（如 `\operatorname`）已在转换时替换为兼容写法。若在浏览器中仍见公式渲染异常，请按上述表单报告具体页面。

### 第三阶段（MkDocs 在线阅读站点）

- 站点使用 MathJax 渲染公式；刷新或跨页跳转后若个别公式未立即排版，切换一次页面或刷新即可。
- 搜索索引覆盖中文站与英文站；首次加载搜索框时索引较大，需稍等。

### 第四阶段（英文版、Notebook 与导读资源）

- **英文版**（[English Edition](en/index.md)）是上游 `smolix/d2l-neu` 英文阅读版的镜像（release 目录 + staging 语言模型开发稿，共 402 页），
  **不是**中文增订章节的逐句翻译；中文版新增的章节与内容目前只有中文。
- **配套 Notebook**（[notebooks/](https://github.com/SIITW/d2l-extended/tree/main/notebooks)）由中文正文自动抽取代码块生成，共 87 章、4920 个代码单元，**尚未在 CI 中执行**；
  部分代码单元是依赖上下文的片段（如续行、占位省略号、需要 GPU/数据集的示例），不能单独通过语法解析，已在 `notebooks/README.md` 如实标注。
- **学习路线、知识图谱、架构图索引、经典论文对应表、数学公式速查**由 `scripts/build_guides.py` 半自动生成：
  先修关系与论文清单为编者整理，架构图索引按题注关键词筛选，均属于**导读性**材料，可能与正文细节存在出入；欢迎指出遗漏。
- **章节独立下载的 ZIP** 由 `scripts/export_chapter.py` 在本地生成（不纳入 Git），请以脚本与在线文件为准。

## 版本记录

| 阶段 / 版本 | 时间 | 内容 |
|---|---|---|
| v1.0.0（本地整理版） | 2026-12-16 | 21 篇 · 87 章 · 807 节；PDF 与 LaTeX 原始工程（通过 GitHub Releases 提供，不入库） |
| 第二阶段：Markdown 转换 | 2026-12 | 87 章正文转为 GitHub Markdown，公式、插图与 TikZ 图保留；见转换报告 |
| 第三阶段：在线阅读站点 | 2026-12 | MkDocs Material + GitHub Pages 上线，含搜索、完整目录与参考文献 |
| 第四阶段：英文版与配套资源 | 2026-12 | 英文阅读版 402 页、87 章 Notebook、学习路线、知识图谱、架构图索引、经典论文表、公式速查、章节下载与勘误页 |

更完整的变更记录（含每次提交对应的内容）见仓库根目录的
[CHANGELOG.md](https://github.com/SIITW/d2l-extended/blob/main/CHANGELOG.md)；
历史版本与发行物见 [Releases](https://github.com/SIITW/d2l-extended/releases)。

## 许可与署名

本书遵循原书与拓展内容的许可协议（详见 [LICENSE](https://github.com/SIITW/d2l-extended/blob/main/LICENSE) 与
[NOTICE.md](https://github.com/SIITW/d2l-extended/blob/main/NOTICE.md)）。
引用或转载时请保留原作者署名，并注明您所依据的版本（提交哈希或访问日期）。
