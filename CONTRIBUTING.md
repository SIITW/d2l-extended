# 参与贡献

感谢你帮助改进《动手学深度学习：拓展与前沿》（非官方中文增订版）。本项目已完成四个阶段建设，并于 2026-12-17 做了全面修订；当前公开维护的是 `docs/` 下的 87 章 Markdown、`assets/` 资源、`notebooks/`、`references/` 与 MkDocs 在线阅读站点。

## 报告勘误

1. 先搜索是否已有相同的 Issue，避免重复。
2. 使用 [勘误 Issue 模板](.github/ISSUE_TEMPLATE/erratum.yml) 提交，尽量写清：
   - 版本（如 `v1.0.0` 或提交哈希）；
   - 位置（章/节号、PDF 页码、公式或图表编号）；
   - 问题描述与依据（论文、推导或底本对照）；
   - 是否为中文增订新增内容（区分底本已有问题与中译/增订新增问题）。
3. 涉及署名、许可或来源的争议，请在 Issue 中附上可核查的出处，不要直接改动许可文件。

## 修改内容（Pull Request）

- **正文以 `docs/` 为准**：原始 LaTeX 源码不随本仓库分发；对正文的修正请直接修改 `docs/` 下对应 Markdown，并同步更新 `scripts/convert_latex_to_md.py` 中的生成规则，避免重新生成时回退。
- **不要改动**署名、许可与上游来源声明（`LICENSE`、`NOTICE.md`、`CITATION.cff`），除非 PR 明确说明理由并给出依据。
- **不要提交大文件**：PDF 等发布物放到 GitHub Releases；`releases/` 下的大文件与 `site/`、`dist/`、`docs/assets/` 均已被 `.gitignore` 忽略；不要提交原始 LaTeX 源码或 LaTeX 压缩包。
- **站点构建**：修改 `docs/`、`assets/`、`mkdocs.yml` 后，请按 [README.md](README.md) 的步骤在本地运行 `mkdocs build`，确认导航与页面正常。
- **导读页面与 Notebook**：`docs/` 下由 `scripts/build_guides.py` 生成的导读页面与 `notebooks/` 由 `scripts/build_notebooks.py` 生成；若改动正文影响它们，请重新运行对应脚本并提交结果。
- **目录变更**：若增删章节或节，请同步更新 `docs/contents.md`、`docs/index.md` 与相关索引文件。
- **代码**：`code/` 与 `notebooks/` 中的示例请标明是否实际运行验证；新增示例请注明依赖与第三方出处/许可。

## 开发流程

```bash
# 本地预览在线阅读站点
pip install -r requirements.txt
cp -a assets docs/assets
mkdocs serve
```

- 阶段 1（已完成）：README、封面 Banner、完整目录、版权署名与发布物准备。
- 阶段 2（已完成）：87 章正文转为 GitHub 可读的 Markdown（保留公式、图片与交叉引用）。
- 阶段 3（已完成）：MkDocs Material + GitHub Pages 在线阅读网站。
- 阶段 4（已完成）：87 章配套 Notebook（未执行）、学习路线/知识图谱/架构图索引/经典论文表/公式速查、章节独立下载与社区勘误页。
- 全面修订（2026-12-17）：篇—章归属重排、站点公式转义修复、勘误 Issue 启用、表格/代码/文本清理、审计脚本与 CI 校验。

## 行为准则

请保持讨论聚焦、尊重他人；引用他人内容时注明出处并遵守相应许可。公开前请注意 [NOTICE.md](NOTICE.md) 中列出的第三方材料授权遗留事项。
