# 快速上手、环境准备与符号速查

全书共 **21 篇 · 87 章 · 807 节**，既适合作为系统查阅的理论参考书，也可以沿着一条精简主线快速走通核心链路。本页补齐在线版缺失的**入门路线、环境配置、硬件分级建议与核心数学符号表**。

## 1. 从 9,203 页到最小闭环（12 章核心主线）

如果希望先建立完整直觉，不必从第 1 章按顺序硬读到第 87 章，建议先走通下面 12 章核心主线，并搭配 8 个**零 GPU、纯 Python 标准库、开箱可跑**的[白盒子实战实验](labs-guide.md)（拧开黑盒框架外壳，在透明小规模环境中直接验证数学不变量与系统数据结构）：

| 阶段 | 核心章节 | 配套白盒子实验（`labs/`） | 掌握目标 |
|---|---|---|---|
| 基础闭环 | [第 1 章 预备知识](part01-foundations/chapter01/README.md) · [第 2 章 线性回归](part01-foundations/chapter02/README.md) · [第 3 章 线性分类](part01-foundations/chapter03/README.md) · [第 4 章 多层感知机](part01-foundations/chapter04/README.md) | — | 张量运算、自动微分、反向传播与泛化基础 |
| 现代架构 | [第 10 章 注意力](part03-sequences-attention/chapter10/README.md) · [第 11 章 Transformer](part03-sequences-attention/chapter11/README.md) | [01 BPE 与因果 GQA KV 缓存](https://github.com/SIITW/d2l-extended/blob/main/labs/01_mini_bpe_and_attention.py) | 手写字节级 BPE 与增量 KV Cache 解码 |
| 预训练与微调 | [第 28 章 使用预训练语言模型](part09-language-models/chapter28/README.md) · [第 31 章 预训练](part09-language-models/chapter31/README.md) · [第 34 章 微调](part11-preference-verification/chapter34/README.md) | [06 LoRA 低秩微调与分组量化](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py) | 分词、预训练目标、缩放定律、LoRA 冻结训练/合并与 INT8/INT4 分组量化 |
| 后训练与对齐 | [第 35 章 偏好优化与强化学习](part11-preference-verification/chapter35/README.md)（配 [第 36 章 蒸馏与推理](part11-preference-verification/chapter36/README.md)） | [02 GRPO / RLVR 与 DAPO 损失](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py) · [07 工具 Loss Masking 与 OPD 蒸馏](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py) | 严格答案解析、组相对优势、Clip-Higher、观察掩码零梯度与在线策略蒸馏 |
| 高效推理 | [第 39 章 推理服务系统](part12-compression-inference/chapter39/README.md)（配 [第 37 章 模型压缩](part12-compression-inference/chapter37/README.md)） | [03 RadixAttention 与分页 KV 调度](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py) | 前缀树复用、分页块分配、连续批处理与分块预填充 |
| RAG 与智能体 | [第 41 章 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)（配 [第 42 章 检索与记忆](part13-agents-reasoning/chapter42/README.md)） | [04 混合检索 RAG](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py) · [05 上下文工程与 Agent Harness](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py) | BM25+稠密 RRF 融合、MCP 协议、窄接口校验与观察掩码 |
| 具身延伸 | [第 76–79 章 世界模型与具身 VLA](part19-world-models-embodied/chapter79/README.md) | [08 2D 具身控制与动作分块（ACT）](https://github.com/SIITW/d2l-extended/blob/main/labs/08_embodied_vla_control_loop.py) | 观测延迟前向补偿、动作分块与指数衰减时序集成 |

- **逐实验原理与输出精读**：先读 [**白盒子实战实验指南**](labs-guide.md)，了解什么是白盒子实验、实测屏幕输出含义及推荐「改参数小实验」。
- **6 篇前沿工程深度专题**：从 [前沿工程专题总览](frontier-engineering.md) 直达 [专题一：上下文工程](frontier/context-engineering.md) · [专题二：Agent Harness 与 MCP/A2A](frontier/agent-harness-protocols.md) · [专题三：Agentic RL 与 OPD](frontier/agentic-rl-opd.md) · [专题四：推理引擎与微调部署](frontier/inference-and-finetuning.md) · [专题五：生产级全栈 RAG](frontier/fullstack-rag.md) · [专题六：具身智能与 VLA 工具链](frontier/embodied-vla-toolchain.md)。
- **更多研究方向**：视觉多模态、强化学习/世界模型、系统工程、数学理论与科学智能路线见 [按研究方向划分的学习路线](learning-paths.md)。

## 2. 环境配置与国内镜像

### 2.1 运行 8 个白盒子实验（零依赖）

`labs/` 下的 8 个实验仅使用 **Python 3.10+ 标准库**，无需安装 PyTorch 或 GPU，任意笔记本电脑均可直接运行并执行内置 `self_test()` 断言（完整解读见 [白盒子实战实验指南](labs-guide.md)）：

```bash
git clone --depth 1 https://github.com/SIITW/d2l-extended.git
cd d2l-extended

python3 labs/01_mini_bpe_and_attention.py
python3 labs/02_grpo_rlvr_verifier.py
python3 labs/03_radix_kv_scheduler.py
python3 labs/04_hybrid_rag_pipeline.py
python3 labs/05_context_agent_harness.py
python3 labs/06_lora_and_quantization.py
python3 labs/07_opd_and_tool_rl_masking.py
python3 labs/08_embodied_vla_control_loop.py
```

### 2.2 分层安装深度学习与大模型生态

推荐使用 Python 3.10–3.12，搭配 `uv` 或 `venv` 创建隔离环境：

```bash
# 使用 uv（推荐）或 python3 -m venv .venv
python3 -m venv .venv && source .venv/bin/activate

# 基础层：张量计算与可视化（覆盖第 1–27 章基础实验）
pip install torch numpy matplotlib pandas jupyter

# 大模型加载与微调层（覆盖第 28–36 章）
pip install transformers datasets accelerate peft trl safetensors

# 进阶选装：按需选择
# - 低显存微调：unsloth / llamafactory
# - 推理服务：vllm 或 sglang（建议 Linux + NVIDIA GPU）
# - RAG 与智能体：mcp、langgraph、rank-bm25、faiss-cpu
```

> **关于正文中的 `d2l.*` 调用**：本书底本与部分代码片段调用了原书配套的 `d2l` 辅助接口，本仓库不内置私有 `d2l` 包，也不附带大模型训练输出；[`notebooks/`](https://github.com/SIITW/d2l-extended/tree/main/notebooks) 是从正文自动抽取的阅读参考版（共 87 章、4,529 个代码单元，**未执行**，部分单元仍依赖上下文或需 GPU/数据集）。零门槛动手练习建议优先从 [白盒子实战实验指南](labs-guide.md) 与 [`labs/`](https://github.com/SIITW/d2l-extended/tree/main/labs) 起步。

### 2.3 国内下载与镜像配置

拉取 Hugging Face 模型或数据集较慢时，可使用镜像或 ModelScope：

```bash
# 临时切换 Hugging Face 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或使用 ModelScope SDK 下载主流开源权重（Qwen / DeepSeek 等）
pip install modelscope
```

## 3. 按硬件分级学习建议

| 硬件档位 | 适合跑什么 | 建议策略 |
|---|---|---|
| **无 GPU / 轻量办公本** | 全部 8 个 `labs/` 白盒子实验（见 [白盒子实战实验指南](labs-guide.md)）；第 1–6、17–25 章小规模张量与数学验证 | 用 CPU + 小维度玩具数据验证形状与梯度，重点看懂原理和算法不变量 |
| **Apple Silicon Mac（16–64 GB 统一内存）** | 第 1–12 章中小网络；0.5B–3B 模型推理与小型 LoRA；Ollama / MLX 本地体验 | 启用 `device='mps'`，大模型优先选 4-bit 量化版本或 Qwen3-0.6B/1.7B |
| **单卡消费级 GPU（16–24 GB）** | 第 6–13、26–31 章；7B–14B 模型 QLoRA / Unsloth 微调；小型 GRPO / SGLang 体验 | 配合 `bfloat16`、梯度检查点与 FlashAttention / SDPA，优先验证单机闭环 |
| **多卡 / 云端 80 GB 集群** | 第 32–39 章分布式并行（FSDP / Megatron）、FP8/NVFP4 量化、多卡 RLVR 与 PD 分离压测 | 按实验预算租用云端算力，提前用小模型跑通脚本与评测再扩大规模 |

## 4. 全书核心数学符号速查

在线版不收录原书 PDF 卷首的完整符号表，下表汇总全书最常用的记号约定：

### 代数与张量

| 符号 | 含义 |
|---|---|
| $x, y$ | 标量 |
| $\mathbf{x}, \boldsymbol{x}$ | 列向量（第 $i$ 个分量记作 $x_i$ 或 $[\mathbf{x}]_i$） |
| $\mathbf{X}, \mathbf{W}$ | 矩阵（转置 $\mathbf{X}^\top$，逆 $\mathbf{X}^{-1}$，伪逆 $\mathbf{X}^+$，Frobenius 范数 $\|\mathbf{X}\|_F$） |
| $\mathsf{X}$ | 高阶张量（阶数 ≥ 3） |
| $\odot$ | 逐元素乘积（Hadamard 积） |
| $\langle \mathbf{x}, \mathbf{y}\rangle$ | 内积 $\mathbf{x}^\top \mathbf{y}$ |
| $\mathbf{I}$ | 单位矩阵 |

### 微积分与优化

| 符号 | 含义 |
|---|---|
| $\nabla_{\mathbf{x}} f(\mathbf{x})$ | 梯度向量 |
| $\mathbf{J}, J_{ij} = \partial y_i / \partial x_j$ | Jacobian 矩阵 |
| $\mathbf{H}, H_{ij} = \partial^2 f / \partial x_i \partial x_j$ | Hessian 矩阵 |
| $\eta$ 或 $\alpha$ | 学习率（步长） |
| $\mathcal{L}(\theta)$ | 损失函数（或目标泛函） |
| $\kappa = L / \mu$ | 光滑度 $L$ 与强凸系数 $\mu$ 之比（条件数） |

### 概率、信息论与深度学习

| 符号 | 含义 |
|---|---|
| $\mathbb{E}_{x\sim p}[f(x)]$ | 随机变量在分布 $p$ 下的期望 |
| $\mathrm{Var}(X), \mathrm{Cov}(X,Y)$ | 方差与协方差 |
| $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | 多元正态分布 |
| $H(p), H(p,q), D_{\mathrm{KL}}(p\|q)$ | 熵、交叉熵与 KL 散度 |
| $I(X;Y)$ | 互信息 |
| $B, n, d, H, V$ | 常见维度：批量大小、序列长度、隐藏宽度、注意力头数、词表大小 |
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | 注意力查询、键、值矩阵 |
| $\pi_\theta(a\mid s), V^\pi(s), Q^\pi(s,a), A^\pi(s,a)$ | 强化学习策略、状态价值、动作价值与优势函数 |

更完整的核心公式推导汇总见 [数学公式速查](math-cheatsheet.md)。
