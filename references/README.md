# references/ — 论文、参考文献与机器可读索引

本目录保存第四阶段生成的机器可读数据文件，供站点导读页面、脚本与外部工具使用：

| 文件 | 说明 | 对应页面 |
|---|---|---|
| `knowledge-graph.json` | 87 章节点与 201 条推荐先修边（编者按全书编排整理，非形式化定理依赖） | [docs/knowledge-graph.md](../docs/knowledge-graph.md) |
| `learning-paths.json` | 7 条研究方向学习路线及阶段划分 | [docs/learning-paths.md](../docs/learning-paths.md) |
| `classic-papers.json` | 613 篇/项经典论文与代表性工作及其对应章节、链接 | [docs/classic-papers.md](../docs/classic-papers.md) |

- 以上 JSON 由 `scripts/build_guides.py` 生成，重新生成会覆盖这些文件。
- 全书中文参考文献见 [docs/references.md](../docs/references.md)；英文版参考文献（由上游 `d2l.bib` 生成）见 [docs/en/references.md](../docs/en/references.md)。
- 原始 LaTeX 工程与 `.bib` 书目**不随本仓库分发**（见 GitHub Releases）；数学专题所参考的「科学空间」文章对应关系记录在未分发的 `latex/course/metadata/科学空间与正文.tsv` 中。
- 论文插图、表格的第三方授权仍需单独核查（参见 `NOTICE.md`）。
