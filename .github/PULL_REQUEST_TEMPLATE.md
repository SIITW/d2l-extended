## 变更内容

<!-- 简要说明本 PR 修改了什么、为什么修改。 -->

## 关联 Issue

<!-- 如有关联勘误或讨论，请填写 #编号。 -->

## 检查清单

- [ ] 我已阅读 [CONTRIBUTING.md](../CONTRIBUTING.md)。
- [ ] 正文改动直接修改 `docs/` 下对应 Markdown，并同步更新相关生成/校验脚本（原始 LaTeX 源码不随本仓库分发）。
- [ ] 未改动署名、许可与上游来源声明（或已在说明中给出依据）。
- [ ] 未提交大型 PDF、ZIP 等发布物（应放入 GitHub Releases）与本地构建产物（`site/`、`dist/`、`docs/assets/`）。
- [ ] 已在本地运行 `python3 scripts/audit_content.py`；若改动 `docs/`、`assets/` 或 `mkdocs.yml`，已运行 `mkdocs build --strict` 与 `python3 scripts/audit_site.py`；若改动正文代码块，已重跑 `scripts/build_notebooks.py` 与 `scripts/check_notebooks.py`。
