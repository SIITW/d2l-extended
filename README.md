<div align="center">

# 动手学深度学习：拓展与前沿

### Dive into Deep Learning · Extended Edition

中文增订版 · PyTorch · **21 篇 · 87 章 · 807 节 · 9,203 页**

[**📖 在线阅读**](https://siitw.github.io/d2l-extended/)　·　[**🔬 白盒子实验**](https://siitw.github.io/d2l-extended/labs-guide/)　·　[**🚀 前沿专题**](https://siitw.github.io/d2l-extended/frontier-engineering/)　·　[**🧭 学习路线**](https://siitw.github.io/d2l-extended/learning-paths/)　·　[**📚 完整目录**](https://siitw.github.io/d2l-extended/contents/)　·　[**📥 下载 PDF**](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0)　·　[**🐛 提交勘误**](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)

</div>

<picture>
  <source srcset="assets/banner/banner.webp" type="image/webp">
  <img src="assets/banner/banner.png" alt="《动手学深度学习：拓展与前沿》封面 Banner">
</picture>

<p align="center"><sub>非官方中文增订版 · 改编自 smolix/d2l-neu 与《动手学深度学习》第二版 · CC BY-SA 4.0 · v1.0.0</sub></p>

## 关于本书

本书以 Alexander J. Smola 的 *Dive into Deep Learning* 第二版（PyTorch 分支）为基础，结合 `smolix/d2l-neu` 开发稿进行系统中文翻译、重组与前沿扩充：从线性回归、自动微分与经典神经网络出发，贯穿 Transformer、大语言模型预训练与后训练、高效推理系统、智能体、扩散与多模态生成、世界模型、具身智能及科学机器学习，并穿插 **15 个数学专题**（共 125 节）。

> **声明**：本书为**非官方中文增订版**，并非 D2L.ai 或原著作者、课程团队的官方出版物。增订内容由编者负责，未经原著作者或课程团队审定。

## 全书内容地图

| 模块 | 篇章范围 | 核心主题 | 在线入口 |
|---|---|---|---|
| **基础与架构** | 第 1–8 篇（第 1–27 章） | 深度学习基础、CNN/视觉、序列与注意力、Transformer、状态空间模型、优化与数学基础、概率推断、强化学习 | [开始阅读](https://siitw.github.io/d2l-extended/part01-foundations/chapter01/) |
| **大模型与智能体** | 第 9–13 篇（第 28–46 章） | 预训练数据与训练、硬件与分布式并行、微调/偏好对齐、蒸馏压缩与推理服务、工具调用、长期记忆、多智能体与可验证推理 | [第 28 章](https://siitw.github.io/d2l-extended/part09-language-models/chapter28/) |
| **多模态与生成** | 第 14–17 篇（第 47–72 章） | 表示与迁移学习、图网络与几何深度学习、推荐/表格/时序、微分方程/流模型/GAN/扩散/自回归扩散、3D/视频/语音/VLM | [第 47 章](https://siitw.github.io/d2l-extended/part14-representation-transfer/chapter47/) |
| **前沿与科学智能** | 第 18–21 篇（第 73–87 章） | 可解释性、因果推断与鲁棒性、世界模型与具身智能、神经算子/分子/AlphaFold/气象/成像、隐私公平与上线维护 | [第 73 章](https://siitw.github.io/d2l-extended/part18-interpretability-failure/chapter73/) |

> 全书实测规模：**21 篇 · 87 章 · 807 节**（正文 682 节 + 数学专题 125 节）· **4,161** 个编号公式 · **2,026** 幅插图（含 1,459 幅 TikZ 矢量 SVG 与 1,119 幅 WebP 原图）· **559** 张表格。

## 阅读与获取

| 形式 | 说明 | 入口 |
|---|---|---|
| **在线阅读站点（推荐）** | MkDocs Material 网页版，支持全书搜索、深浅色主题、MathJax 公式复制与分模块导航 | [siitw.github.io/d2l-extended](https://siitw.github.io/d2l-extended/) |
| **整书 PDF（v1.0.0）** | 9,203 页完整排版版（151.3 MiB），含卷首说明、符号表与后置附录/索引，附 `SHA256SUMS` | [下载 v1.0.0 PDF](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0) |
| **零 GPU 白盒子实战实验（`labs/`）** | **什么是白盒子实验？** 把 PyTorch / vLLM / TRL 等黑盒框架的外壳拧开看齿轮——8 个仅依赖 Python 3.10+ 标准库的独立脚本（BPE+GQA、GRPO/DAPO、RadixAttention、混合 RAG、MCP Agent Harness、LoRA+分组量化、工具 Loss Masking+OPD、2D 具身 ACT 动作分块），任意笔记本 CPU 一秒跑完并执行内置数学/状态机 `self_test()` 断言（与 `notebooks/` 正文参考版不同，开箱即跑、绝不虚构 GPU 曲线） | [白盒子实战实验指南](https://siitw.github.io/d2l-extended/labs-guide/) · [labs/ 源码](labs/README.md) |
| **前沿工程深度专题（6 章）** | 面向 2025–2026 生产工程落地的 6 篇深度增订章：上下文工程与 Prefix Caching、Agent Harness / MCP / A2A / Skills、Agentic RL 与 OPD、推理引擎与低门槛微调、生产级全栈 RAG、具身智能与世界模型工具链 | [前沿工程专题总览](https://siitw.github.io/d2l-extended/frontier-engineering/) |
| **配套 Jupyter Notebook** | 87 章各一份 `.ipynb`（共 4,529 个代码单元、12,066 个 Markdown 单元，由正文自动抽取、尚未执行；已深度修复跨页/插图断裂与误标代码块，语法告警由 958 → 452 → **12**，80/87 章零告警） | [notebooks/](notebooks/README.md) |
| **离线 Markdown / 按章导出** | 浅克隆本仓库即可离线阅读，或用 `scripts/export_chapter.py` 按章打包 ZIP | [离线阅读说明](https://siitw.github.io/d2l-extended/downloads/) |

> **版本覆盖说明**：在线版与 `docs/` 收录全部 **87 章正文**（含数学专题、习题与参考文献）；PDF 另含卷首说明、安装指南、符号表及后置附录与索引。原始 LaTeX 工程不随仓库分发。

## 导读与速查工具

| 页面 | 内容简介 |
|---|---|
| [快速上手、环境准备与符号速查](https://siitw.github.io/d2l-extended/getting-started/) | 12 章核心主线、8 个白盒子实验、Python/PyTorch 安装与国内镜像、按硬件分级建议及核心数学符号表 |
| [白盒子实战实验指南](https://siitw.github.io/d2l-extended/labs-guide/)（源码：[`docs/labs-guide.md`](docs/labs-guide.md)） | 讲透什么是「白盒子实验」、零 GPU 验证不变量方法论，以及全部 8 个 `labs/` 实验的源码思路、实测输出逐项解读与改参数实验 |
| [前沿工程专题总览](https://siitw.github.io/d2l-extended/frontier-engineering/)（6 篇深度专题） | [专题一：上下文工程](https://siitw.github.io/d2l-extended/frontier/context-engineering/) · [专题二：Agent Harness/MCP/A2A](https://siitw.github.io/d2l-extended/frontier/agent-harness-protocols/) · [专题三：Agentic RL/OPD](https://siitw.github.io/d2l-extended/frontier/agentic-rl-opd/) · [专题四：推理引擎与微调](https://siitw.github.io/d2l-extended/frontier/inference-and-finetuning/) · [专题五：生产级全栈 RAG](https://siitw.github.io/d2l-extended/frontier/fullstack-rag/) · [专题六：具身智能与 VLA 工具链](https://siitw.github.io/d2l-extended/frontier/embodied-vla-toolchain/) |
| [按研究方向划分的学习路线](https://siitw.github.io/d2l-extended/learning-paths/) | 7 条专题学习路线（大模型、视觉多模态、RL/世界模型、系统推理、数学理论、科学智能、可信运维） |
| [全书知识图谱与先修关系](https://siitw.github.io/d2l-extended/knowledge-graph/) | 87 章、201 条推荐先修边的 Mermaid 关系图与逐章查询表（数据见 [`references/`](references/README.md)） |
| [数学公式速查](https://siitw.github.io/d2l-extended/math-cheatsheet/) | 线性代数、微积分、优化、概率统计、信息论与深度学习核心公式 |
| [经典论文与章节对应表](https://siitw.github.io/d2l-extended/classic-papers/) | 613 篇/项代表性论文按篇归类，直达原始文献与对应章节 |
| [模型架构图索引](https://siitw.github.io/d2l-extended/architecture-index/) | 按篇整理的 280 幅核心 TikZ 架构与计算流程图索引 |
| [完整目录](https://siitw.github.io/d2l-extended/contents/) · [参考文献](https://siitw.github.io/d2l-extended/references/) · [勘误与反馈](https://siitw.github.io/d2l-extended/errata/) · [llms.txt](https://siitw.github.io/d2l-extended/llms.txt) | 全书 807 节直达目录、参考文献汇总、社区勘误与 AI 编程工具索引 |

## 署名与许可

| 身份 | 署名 |
|---|---|
| 原著作者 | Alexander J. Smola |
| 第一版作者 | Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola |
| 中文译编与增订 | Xianyu Wang & Chatgpt6.3 Astra（部分新增章节与数学专题由 Codex 辅助编写） |
| 原始项目 | `smolix/d2l-neu`（第 31、32 章译自其 `e1227f2` 版） |
| 教材许可 | [CC BY-SA 4.0](LICENSE) |

详细修改说明、上游署名与第三方材料核查声明见 [NOTICE.md](NOTICE.md)。

<details>
<summary><strong>开发者指南：仓库结构、本地预览与参与贡献</strong></summary>

### 仓库结构

```text
d2l-extended/
├── docs/          # 87 章 Markdown 正文、6 篇前沿工程专题（docs/frontier/）、白盒子实验指南与站点样式
├── assets/        # 横向封面 Banner、WebP 原书插图（1,119）、TikZ SVG（1,459）
├── labs/          # 8 个零 GPU 纯 Python 标准库白盒子实验（内置自测断言）
├── notebooks/     # 87 章自动抽取的 Jupyter Notebook
├── references/    # 知识图谱、学习路线与经典论文的 JSON 数据
├── scripts/       # 转换、导读/Notebook 生成、章节导出、MkDocs 钩子与审计脚本
├── mkdocs.yml     # MkDocs Material 站点配置
└── .github/       # GitHub Pages 自动构建部署与勘误 Issue 模板
```

### 本地预览与自检

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

rm -rf docs/assets && cp -a assets docs/assets
mkdocs serve                       # 本地预览 http://127.0.0.1:8000/
mkdocs build --clean --strict      # 严格构建（与 CI 一致）
python3 scripts/audit_content.py   # 内容与结构自检
python3 scripts/audit_site.py      # 构建产物自检
```

PDF 校验（下载 Release 中的 PDF 与 `SHA256SUMS` 到同目录）：

```bash
shasum -a 256 -c SHA256SUMS
```

欢迎通过 [勘误 Issue 模板](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml) 反馈问题，或阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [scripts/README.md](scripts/README.md) 参与维护。版本变更见 [CHANGELOG.md](CHANGELOG.md)。

</details>
