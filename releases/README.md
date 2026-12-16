# releases/ — 本地发布的 v1.0.0 发布物

本目录保存按方案第四节准备好的第一发行版文件（**仅本地准备，尚未上传到 GitHub Releases，也没有推送到任何远程**）：

```text
releases/v1.0.0/
├── D2L-Extended-v1.0.0-zh.pdf    # 中文版 PDF，9,203 页，151.3 MiB（非官方中文增订版）
├── D2L-Extended-v1.0.0-LaTeX.zip # 完整 LaTeX 工程压缩包，11,219 个文件，197.4 MiB
└── SHA256SUMS                    # 上述两个文件的 SHA-256 校验和
```

## 说明

- 大文件（`*.pdf`、`*.zip`）不纳入 Git，已在根目录 `.gitignore` 中按 `/releases/**/` 路径排除；本说明与 `v1.0.0/SHA256SUMS` 随仓库保留。
- 生成方式：`D2L-Extended-v1.0.0-zh.pdf` 为交付件 `D2L-zh-signed.pdf` 的逐字节副本；`D2L-Extended-v1.0.0-LaTeX.zip` 为交付件 `D2L-zh-signed-LaTeX.zip` 的逐字节副本（未修改压缩包内容）。
- 校验：`cd releases/v1.0.0 && shasum -a 256 -c SHA256SUMS`。

## 发布计划（待办）

公开发布时，把 `v1.0.0/` 中的三个文件上传到 GitHub Releases，标签 `v1.0.0`，标题可用「v1.0.0 — 首次发布：87 章中文署名版《动手学深度学习：拓展与前沿》」；上传后把 Releases 链接回填到根目录 `README.md` 与 `README.en.md`。
