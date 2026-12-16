# 参与贡献

感谢你帮助改进《动手学深度学习：拓展与前沿》（非官方中文增订版）。本项目仍处于分阶段建设期，当前完成的是**第一阶段**：LaTeX 工程、README、封面 Banner、完整目录、版权署名与本地发布物。

## 报告勘误

1. 先搜索是否已有相同的 Issue，避免重复。
2. 使用 [勘误 Issue 模板](.github/ISSUE_TEMPLATE/erratum.yml) 提交，尽量写清：
   - 版本（如 `v1.0.0` 或提交哈希）；
   - 位置（章/节号、PDF 页码、公式或图表编号）；
   - 问题描述与依据（论文、推导或底本对照）；
   - 是否与英文底本一致（区分底本已有问题与中译/增订新增问题）。
3. 涉及署名、许可或来源的争议，请在 Issue 中附上可核查的出处，不要直接改动许可文件。

## 修改内容（Pull Request）

- **唯一内容源是 `latex/`**：请不要手工编辑多份正文；后续阶段的 `docs/` 章节 Markdown 与在线阅读网站将由脚本从 LaTeX 生成。
- **不要改动**署名、许可与上游来源声明（`LICENSE`、`NOTICE.md`、`CITATION.cff`），除非 PR 明确说明理由并给出依据。
- **不要提交大文件**：PDF、LaTeX 压缩包等发布物放到 GitHub Releases（本地准备目录 `releases/` 已被 `.gitignore` 忽略）；不要提交 `latex/build/` 等构建产物。
- **LaTeX 构建**：在 `latex/` 下执行 `bash tools/build.sh full`（需 Linux、TeX Live 2026、Biber、Python 3.12）；如果只改了少量文件，也请在 PR 中注明是否完成过完整编译与交叉引用检查。
- **目录变更**：若增删章节或节，必须同步更新 `latex/body-list.tex` / `course/order` / `course/metadata/sections.tsv`，并在后续阶段重新生成 `docs/contents.md` 与网站导航。
- **代码**：随书代码与 `code/`、`labs/` 保持一致；新增示例请标明是否实际运行验证。

## 开发流程

```bash
# 克隆后在 LaTeX 工程目录构建
cd latex
bash tools/build.sh full
```

- 阶段 1（已完成）：LaTeX 工程入库、README/目录/许可署名/发布物/本地初始提交。
- 阶段 2（计划）：将 87 章正文转为 GitHub 可读的 Markdown（保留公式、图片与交叉引用）。
- 阶段 3（计划）：MkDocs Material + GitHub Pages 在线阅读网站（搜索、学习路线、知识图谱、章节独立下载）。
- 阶段 4（计划）：英文版与配套 Notebook，持续跟进经典论文与研究进展。

## 行为准则

请保持讨论聚焦、尊重他人；引用他人内容时注明出处并遵守相应许可。公开前请注意 [NOTICE.md](NOTICE.md) 中列出的第三方材料授权遗留事项。
