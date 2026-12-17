# releases/ — v1.0.0 发布物

第一发行版 `v1.0.0` 已通过 GitHub Releases 发布：
<https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0>

已上传的发布资产：

| 文件 | 内容 | 大小 |
|---|---|---:|
| `D2L-Extended-v1.0.0-zh.pdf` | 中文版 PDF，9,203 页（非官方中文增订版） | 151.3 MiB |
| `SHA256SUMS` | 该 PDF 的 SHA-256 校验和 | — |

本地副本 `releases/v1.0.0/`：

```text
releases/v1.0.0/
├── D2L-Extended-v1.0.0-zh.pdf    # 中文版 PDF，9,203 页，151.3 MiB
├── D2L-Extended-v1.0.0-LaTeX.zip # 完整 LaTeX 工程压缩包，11,219 个文件，197.4 MiB（仅本地保留）
└── SHA256SUMS                    # 已分发 PDF 的 SHA-256 校验和
```

## 说明

- 大文件（`*.pdf`、`*.zip`）不纳入 Git，已在根目录 `.gitignore` 中按 `/releases/**/` 路径排除；本说明与 `v1.0.0/SHA256SUMS` 随仓库保留。
- `D2L-Extended-v1.0.0-zh.pdf` 为交付件 `D2L-zh-signed.pdf` 的逐字节副本（SHA-256：`f4a6746bfbdfedf5375f5cf8aa6b8983dba29b402e7d6acc89ba2680a86b1fc1`）。
- 按项目要求，**原始 LaTeX 源码不随 Git 仓库或 GitHub Releases 分发**；`D2L-Extended-v1.0.0-LaTeX.zip` 仅保留在本地 `releases/v1.0.0/`，其校验和不再列入公开的 `SHA256SUMS`。
- 校验（在仓库根目录执行）：

  ```bash
  cd releases/v1.0.0 && shasum -a 256 -c SHA256SUMS
  ```

  或下载 Release 资产后：`shasum -a 256 -c SHA256SUMS`。
