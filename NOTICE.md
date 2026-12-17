# NOTICE — 版权、署名与修改说明

本仓库收录的是 **《动手学深度学习：拓展与前沿》（Dive into Deep Learning: Extended Edition）**，一部**非官方中文增订版**。本文件说明上游来源、署名、修改内容、许可与仍需单独核查的第三方材料，以配合 [LICENSE](LICENSE)（CC BY-SA 4.0）履行署名（BY）与相同方式共享（SA）义务。

> 说明：本文件引用的 `course/front.tex`、`textbook/guide.tex` 等路径均指**交付的 LaTeX 工程**（仅作转换来源，**不随本仓库或 GitHub Releases 分发**）；本仓库公开维护的是 `docs/` 下的 Markdown。文中章号、专题编号一律以本版成书目录为准（见 [docs/contents.md](docs/contents.md) 与 PDF 目录）。

## 1. 上游与底本

- **底本**：*Dive into Deep Learning*（动手学深度学习）第二版，PyTorch 分支，英文稿版本 2026.11.26（见交付工程 `course/front.tex` 与 `source-version.tex`）。
- **原始项目**：`smolix/d2l-neu`（原著作者的 D2L 开发仓库）。**第 31、32 章**译自其 `e1227f2b2fae26199e33f27219bfd80589c918c5` 版，包括该稿所附的代码、图表与输出（见交付工程 `course/front.tex`）。
- **第一版作者**：Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola。
- **原著作者**：Alexander J. Smola。
- **本版中文译编与增订**：Xianyu Wang & Chatgpt6.3 Astra（见交付工程 `cover/cover.tex`、`main.tex` 与 PDF 元数据）。
- **AI 辅助与新增内容**：卷首「版本与编写说明」（交付工程 `course/front.tex`）与 `textbook/guide.tex` 说明，**第 33–41 章**等九章及新增章节、数学专题和补充讲解由 **Codex** 编写，所用例题及其分析由编者负责；`source-version.tex` 扉页说明署「中文译编 Codex」。源码中没有单独的「ChatGPT」字样。

## 2. 许可

- 本仓库整体以 **Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0）** 许可发布，许可证全文见 [LICENSE](LICENSE)（Creative Commons 官方发布的法律文本，取自 `creativecommons.org/licenses/by-sa/4.0/legalcode.txt`；交付工程另附上游副本 `metadata/upstream-d2l-neu-LICENSE.txt`，工程内 `textbook/metadata/upstream-d2l-neu-LICENSE.txt` 为同一份副本）。
- 交付的 LaTeX 工程压缩包内**没有仓库根目录下的单独 LICENSE 文件**；唯一的上游许可文件是上述 `metadata/upstream-d2l-neu-LICENSE.txt`（CC BY-SA 4.0 全文），另有字体目录下的若干字体许可文件（如工程内 `fonts/d2l-neu/SourceSans3-LICENSE.md`、`SourceSerif4-LICENSE.md`，`figures/ch*-fonts/` 下的 Noto、Unifont 许可等）。
- CC BY-SA 4.0 允许翻译、修改与再分发，但要求合理署名、标明修改、保留许可声明，并以相同方式共享。

## 3. 修改说明（相对上游底本）

依据交付工程中的 `course/front.tex`（版本与编写说明）、`course/crosswalk.tex`（新旧章号对照）与 `textbook/guide.tex`（编写依据与课外阅读），本版相对于 D2L 第二版底本的主要修改为：

1. **中文翻译**：将底本及各来源章节译为中文，保留原书代码、图表、输出与参考文献。
2. **重新编排**：按学习顺序重组为 **21 篇、87 章**，并按本版成书目录重新指派章号；增设逐节目录、新旧章号对照、模型与系统图索引、术语表等导航内容。
3. **新增章节与拓展**：第 31、32 章译自 smolix/d2l-neu 开发稿；第 33–41 章等九章据开发稿的节题与提纲编写正文；新增智能体拓展（第 43–46 章等）、第 87 章、若干贯穿例题及「补充讲解」。
4. **数学专题**：新增 **15 个数学专题**（3A、4A、9A、10A、11A、11B、12A、13A、19A、21A、29A、42A、63A、64A、64B），穿插在相应章节内，合计 125 个专题节；选题参考苏剑林在「科学空间」（kexue.fm）发表的文章及有关论文，并给出所用假设与文献。
5. **图表与排版**：新增插图采用可编译的 TikZ 源码；保留原图与代码输出；页码、图表与公式编号随课程次序重排，带 S/B/F 等字母的编号用于章内增订内容。

本仓库的 Markdown 正文由上述交付工程转换而来；转换脚本与公开仓库都不包含、也不再分发 LaTeX 源码，后续修正直接维护 `docs/` 下的 Markdown 与 `scripts/` 中的脚本。

## 4. 非官方声明

本版是**非官方中文增订版**，并非 D2L.ai、原著作者或 D2L 课程团队的官方出版物。交付工程 `textbook/guide.tex` 明确写明：「本册的扩充内容由编者负责，未由原著作者或课程团队审定。」不得明示或暗示原著作者或课程团队对本版给予认可、赞助或背书。

## 5. 遗留事项：第三方材料授权仍需单独核查

上游 CC BY-SA 4.0 不能自动覆盖书中包含的全部第三方材料。**以下事项尚未核查完毕，公开发布前应逐项确认授权范围与署名要求；本仓库不对此作出「已核查完成」的结论：**

- **原书插图、图表与底本 PDF**：源自 D2L / smolix/d2l-neu 的原图、截图与代码输出（如交付工程 `graphics/`、`figures/` 中保留的原图与 `pdf`/`png` 素材）。
- **第三方论文插图与表格**：从论文、教程或课程（含课件中引用的 CS336、CS329A、CS329Z 等资料）转引或改绘的图、表与数据。
- **字体**：交付工程 `fonts/d2l-neu/`（Source Sans 3、Source Serif 4 等）、`figures/ch*-fonts/`（Noto、Unifont、DejaVu 等）及各字体目录中的许可文件所适用的条款。本仓库不分发字体文件；网页字体回退到系统字体。
- **代码**：随书代码片段、代码输出与示例清单（交付工程 `code/`、`labs/`）的来源与再分发条件。
- **科学空间文章**：数学专题参考的 kexue.fm 文章（清单见交付工程 `course/metadata/科学空间与正文.tsv`），其内容与引文的授权需另行确认。
- **数据集、模型与基准**：正文提及的数据集、模型权重、排行榜与 API 条款仅作教学讨论，不随本仓库分发，但其引用与截图仍应核对来源条款。

## 6. 联系与勘误

如发现内容或署名问题，请通过仓库的勘误 Issue 模板（`.github/ISSUE_TEMPLATE/erratum.yml`）提交；仓库 Issues 已启用，模板会自动添加 `erratum` 标签；具体流程见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [docs/errata.md](docs/errata.md)。
