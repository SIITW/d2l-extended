# 离线阅读与下载

除了直接在线阅读，本书提供整书 PDF、配套 Jupyter Notebook 以及离线 Markdown 仓库三种获取方式。

## 1. 整书 PDF（v1.0.0）

完整排版版共 **9,203 页**（151.3 MiB），包含在线版未收录的卷首说明、安装指南、符号表与后置附录/索引，通过 GitHub Releases 分发：

- 下载地址：[v1.0.0 Release 页面](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0)（`D2L-Extended-v1.0.0-zh.pdf` 与 `SHA256SUMS`）
- 下载完成后可在同目录校验完整性：

~~~bash
shasum -a 256 -c SHA256SUMS
~~~

> 在线版持续接收勘误更新，排版、页码与个别细节可能与 `v1.0.0` PDF 存在差异。

## 2. 配套 Jupyter Notebook

全书 87 章各对应一个 `.ipynb` 文件，按篇存放在 [`notebooks/`](https://github.com/SIITW/d2l-extended/tree/main/notebooks) 目录（例如第 11 章为 `notebooks/part03-sequences-attention/chapter11.ipynb`）。

- 索引与使用说明见 [notebooks/README.md](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md)。
- Notebook 由正文代码块自动抽取、**尚未执行**，部分单元为依赖上下文的片段；运行前请先配置 PyTorch 与 `d2l` 环境。

## 3. 离线 Markdown 与按章导出

如需在本地完整保留插图与跨章链接，建议浅克隆仓库：

~~~bash
git clone --depth 1 https://github.com/SIITW/d2l-extended.git
cd d2l-extended
~~~

如需把单章（含章首页、各节、数学专题、习题及引用的图片）打包为独立 ZIP，可运行导出脚本（章号 `1`–`87`）：

~~~bash
# 导出单章（以第 11 章 Transformer 为例）
python3 scripts/export_chapter.py --chapter 11

# 一次导出全部 87 章
python3 scripts/export_chapter.py --all
~~~

导出的文件位于 `dist/chapters/d2l-extended-chapterNN.zip`，解压后章内图片路径可直接渲染；单章 ZIP 中指向其他章节的跨章链接需在完整仓库中打开。

> 提示：全书章节列表可在 [完整目录](contents.md) 或 [首页](index.md) 中查看。原始 LaTeX 工程不随仓库或 Releases 分发。
