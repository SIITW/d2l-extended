# 参与贡献

感谢你帮助改进《动手学深度学习：拓展与前沿》（非官方中文增订版）。本仓库公开维护 `docs/` 下的 87 章 Markdown、`assets/` 插图资源、`notebooks/`、`references/` 以及 MkDocs 在线阅读站点。

## 报告勘误

1. 先在 [Issues](https://github.com/SIITW/d2l-extended/issues) 中搜索，避免重复提交。
2. 使用 [勘误 Issue 模板](.github/ISSUE_TEMPLATE/erratum.yml) 提交，建议注明：
   - **版本**：在线站点访问日期、提交哈希或发行版本号（如 `v1.0.0`）；
   - **位置**：章/节号、公式/图表编号或页面链接；
   - **问题描述与依据**：原书对照、推导步骤或参考文献。
3. 涉及署名、许可或来源的事项，请附可核查出处，勿直接修改许可文件。

## 提交修改（Pull Request）

- **正文以 `docs/` 为准**：原始 LaTeX 源码不随本仓库分发；正文勘误请直接修改 `docs/` 下对应 Markdown，必要时同步更新 `scripts/` 中的生成或校验规则。
- **勿改动版权声明**：除非 PR 明确说明理由并附依据，请勿改动 `LICENSE`、`NOTICE.md`、`CITATION.cff`。
- **勿提交大文件与构建产物**：整书 PDF 仅通过 GitHub Releases 分发；`site/`、`dist/`、`docs/assets/` 已写入 `.gitignore`。
- **同步生成文件**：若改动影响导读页或代码块，请重新运行 `python3 scripts/build_guides.py` 或 `python3 scripts/build_notebooks.py`。

## 本地构建与自检

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 临时复制资源到 docs/assets/（已加入 .gitignore）
rm -rf docs/assets && cp -a assets docs/assets

mkdocs serve                       # 本地预览 http://127.0.0.1:8000/
mkdocs build --clean --strict      # 严格构建（与 CI 一致）
python3 scripts/audit_content.py   # 内容与结构自检
python3 scripts/audit_site.py      # 构建产物自检
python3 scripts/check_notebooks.py # Notebook 结构自检
```

## 行为准则

请保持讨论聚焦、尊重他人；引用外部材料时请注明出处并遵守相应许可（第三方材料说明见 [NOTICE.md](NOTICE.md)）。
