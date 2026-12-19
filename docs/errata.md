# 勘误与反馈

欢迎对正文翻译、数学推导、插图图表、代码示例或页面排版提交勘误与改进建议。

## 如何提交勘误

1. **推荐**：填写 [勘误 Issue 表单](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)，系统会自动标记 `erratum` 标签。
2. 提交前可先在 [Issues 列表](https://github.com/SIITW/d2l-extended/issues) 搜索是否已有相同反馈。
3. 如希望直接提交修正 PR，请先阅读 [CONTRIBUTING.md](https://github.com/SIITW/d2l-extended/blob/main/CONTRIBUTING.md)。

提交时建议附上：**所在版本/访问日期**、**章/节号或页面链接**、**问题说明与参考依据**。

## 处理流程

| 环节 | 说明 |
|---|---|
| 受理 | 确认可复现并归类问题类型（文字、公式、图表、代码或链接） |
| 核实 | 对照原书、论文或推导确认修正方案 |
| 修正与发布 | 更新对应 Markdown 后由 GitHub Pages 自动重新部署，重要改动记入 [CHANGELOG.md](https://github.com/SIITW/d2l-extended/blob/main/CHANGELOG.md) |

## 已知范围与使用说明

- **在线版覆盖范围**：在线阅读站点收录全部 **87 章正文**（含数学专题、习题与参考文献）；整书 PDF 另含卷首说明、安装指南、符号表及后置附录与索引。
- **配套 Notebook**：全书 87 章共抽取 5089 个代码单元（12066 个 Markdown 单元），尚未在 CI 中自动执行；其中 958 个为依赖上下文的教学片段，无法单独解析，详见 [notebooks/README.md](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md)。
- **导读材料**：学习路线、知识图谱、经典论文表、模型架构图索引与公式速查均为编者整理的导读工具，如发现遗漏或偏差欢迎指正。
- **历史引用与页码**：少数指向 PDF 卷首前言或纸质页码的交叉引用，以及正文中的 `[Sxx]`/`[Bxx]`/`[Txx]` 扩展文献编号（对应 PDF 后置专题文献表，在线版未收录），在网页版保留为纯文本；原始 LaTeX 源码不随仓库分发。

## 发行版本

| 版本 | 时间 | 说明 |
|---|---|---|
| `v1.0.0` | 2026-12 | 21 篇 · 87 章 · 807 节；完整排版中文 PDF 通过 [GitHub Releases](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0) 发布 |
| 在线阅读版 | 持续更新 | MkDocs Material 网页版、配套 Notebook、导读工具与社区勘误持续修订（见 [CHANGELOG.md](https://github.com/SIITW/d2l-extended/blob/main/CHANGELOG.md)） |

## 署名与许可

本书遵循 [CC BY-SA 4.0](https://github.com/SIITW/d2l-extended/blob/main/LICENSE) 协议发布，上游署名与修改说明见 [NOTICE.md](https://github.com/SIITW/d2l-extended/blob/main/NOTICE.md)。引用或转载时请保留署名并注明访问日期或版本号。
