# .github/workflows/

- `deploy-docs.yml`：在推送到 `main`（或手动 dispatch）时安装 `requirements.txt`，把仓库根目录的 `assets/` 临时复制到 `docs/assets/`，运行 `mkdocs build` 生成 `site/`，并通过 GitHub Pages Actions（`configure-pages` / `upload-pages-artifact` / `deploy-pages`）发布到 <https://siitw.github.io/d2l-extended/>。
- 全书 LaTeX 构建耗时较长且需要完整 TeX Live 2026 + Biber + Python 3.12 环境，不适合最小 CI；LaTeX 源码不随本仓库分发。
