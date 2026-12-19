# 前沿工程专题总览

本书 87 章已经奠定了系统的数学原理与机制基础。**前沿工程专题**面向 2025–2026 主流开源工程实践与前沿复现，以 **6 篇独立深度增订章**（`docs/frontier/`）系统打通「教材原理 → 生产架构与协议 → 零 GPU 白盒子实验」的完整闭环。

> **写作边界与约定**：全部 6 篇专题均遵循与本书正文一致的数学严谨度——只呈现确定性解析推导、架构权衡矩阵、常见线上失效模式与可运行最小片段，**不虚构任何 GPU 训练曲线、真机成功率或榜单实测数字**。零 GPU 动手验证请配套阅读 [**白盒子实战实验指南**](labs-guide.md)（共 8 个纯 Python 标准库实验）。

---

## 专题全景地图

```mermaid
flowchart TB
    HUB["前沿工程专题总览<br/>(衔接教材 87 章与 8 个白盒子实验)"]
    HUB --> T1["专题一：上下文工程与记忆治理<br/>L1–L5 分层 · Prefix Caching · 纪元压实"]
    HUB --> T2["专题二：Agent Harness 与协议生态<br/>窄接口 · MCP / A2A · Skills · Coding / GUI"]
    HUB --> T3["专题三：Agentic RL 与在线策略蒸馏<br/>GRPO / DAPO / GSPO / CISPO · OPD · Loss Mask"]
    HUB --> T4["专题四：推理引擎与低门槛微调部署<br/>Roofline · Paged/Radix KV · PD 分离 · 量化"]
    HUB --> T5["专题五：生产级全栈 RAG 与评测闭环<br/>版面解析 · 父子块 · BM25+稠密+RRF · 重排"]
    HUB --> T6["专题六：具身智能与世界模型工具链<br/>ROS 2 · LeRobot · ACT / Diffusion / VLA · Sim2Real"]
    T1 -.-> LAB["白盒子实战实验指南<br/>(labs/ 01–08 · 零 GPU 纯标准库)"]
    T3 -.-> LAB
    T4 -.-> LAB
    T5 -.-> LAB
    T6 -.-> LAB
```

| 专题 | 深度正文入口 | 对应教材章节 | 配套白盒子实验（`labs/`） |
|---|---|---|---|
| **专题一** | [上下文工程、Prompt Caching 与长程记忆治理](frontier/context-engineering.md) | [第 28 章](part09-language-models/chapter28/README.md) · [第 39 章](part12-compression-inference/chapter39/README.md) · [第 41 章](part13-agents-reasoning/chapter41/README.md) · [第 42 章](part13-agents-reasoning/chapter42/README.md) | [`Lab 03`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py) · [`Lab 05`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py) |
| **专题二** | [Agent Harness、MCP/A2A 协议、Agent Skills 与 Coding/GUI Agent](frontier/agent-harness-protocols.md) | [第 41 章](part13-agents-reasoning/chapter41/README.md) · [第 43 章](part13-agents-reasoning/chapter43/README.md) · [第 45 章](part13-agents-reasoning/chapter45/README.md) | [`Lab 05`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py) |
| **专题三** | [Agentic RL、多轮工具强化学习与在线策略蒸馏](frontier/agentic-rl-opd.md) | [第 35 章](part11-preference-verification/chapter35/README.md) · [第 36 章](part11-preference-verification/chapter36/README.md) · [第 41 章](part13-agents-reasoning/chapter41/README.md) · [第 44 章](part13-agents-reasoning/chapter44/README.md) | [`Lab 02`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py) · [`Lab 07`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py) |
| **专题四** | [现代推理引擎架构与低门槛微调部署](frontier/inference-and-finetuning.md) | [第 32 章](part10-hardware-parallel/chapter32/README.md) · [第 33 章](part10-hardware-parallel/chapter33/README.md) · [第 34 章](part11-preference-verification/chapter34/README.md) · [第 37 章](part12-compression-inference/chapter37/README.md) · [第 38 章](part12-compression-inference/chapter38/README.md) · [第 39 章](part12-compression-inference/chapter39/README.md) | [`Lab 01`](https://github.com/SIITW/d2l-extended/blob/main/labs/01_mini_bpe_and_attention.py) · [`Lab 03`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py) · [`Lab 06`](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py) |
| **专题五** | [生产级全栈 RAG 架构与评测闭环](frontier/fullstack-rag.md) | [第 29 章](part09-language-models/chapter29/README.md) · [第 42 章](part13-agents-reasoning/chapter42/README.md) · [第 25 章](part07-structured-inference/chapter25/README.md) · [第 71 章](part17-multimodal/chapter71/README.md) | [`Lab 04`](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py) |
| **专题六** | [具身智能与世界模型工程工具链](frontier/embodied-vla-toolchain.md) | [第 76 章](part19-world-models-embodied/chapter76/README.md) · [第 77 章](part19-world-models-embodied/chapter77/README.md) · [第 78 章](part19-world-models-embodied/chapter78/README.md) · [第 79 章](part19-world-models-embodied/chapter79/README.md) | [`Lab 08`](https://github.com/SIITW/d2l-extended/blob/main/labs/08_embodied_vla_control_loop.py) |

---

## 六大专题核心导读

### 1. [专题一：上下文工程、Prompt Caching 与长程记忆治理](frontier/context-engineering.md)

从单轮「提示词工程」升级为多轮「上下文编译器 $\Phi(E_m, \mathcal{M}_m, B_m)$」：拆解面向 KV Prefix Caching 的 **L1–L5 分层架构**、多轮 $O(T^2)$ 计费与 TTFT 解析节省模型、**Context Rot 与 Lost-in-the-Middle** 的注意力稀释机理、**Observation Masking / Summarization / Compaction** 权衡与双水位纪元压实，以及工作区草稿本、大观察落盘与版本化外置记忆治理。

- **进入专题**：[阅读专题一全文 →](frontier/context-engineering.md) · **动手实验**：[白盒子实战实验指南（Lab 03 / Lab 05）](labs-guide.md)

### 2. [专题二：Agent Harness、MCP/A2A 协议、Agent Skills 与 Coding/GUI Agent](frontier/agent-harness-protocols.md)

紧扣 **Agent = Model + Harness** 架构公式：深入拆解窄接口 JSON Schema 严格校验与权限交集 $\mathcal{A}_{\mathrm{eff}}$、**MCP（JSON-RPC 2.0 握手与发现）**、**A2A（Agent Card 与 Task 状态机）**、**Agent Skills（`SKILL.md` 三层渐进式披露）** 与 **Subagents** 的五维对比，梳理沙盒隔离、Tier 0–2 人机审批 `interrupt`、Trace 账本、幂等键与预算熔断，并深度剖析 **Coding Agent**（ACI、乐观最小 Diff、防篡改测试）与 **GUI / Browser Agent** 的落地护栏。

- **进入专题**：[阅读专题二全文 →](frontier/agent-harness-protocols.md) · **动手实验**：[白盒子实战实验指南（Lab 05）](labs-guide.md)

### 3. [专题三：Agentic RL、多轮工具强化学习与在线策略蒸馏](frontier/agentic-rl-opd.md)

系统打通 2025–2026 后训练算法谱系：给出 **PPO / GRPO / DAPO（Clip-Higher + 动态采样 + 词元级损失 + 过长塑形）/ GSPO（面向 MoE 与长 CoT 的序列级重要性比率）/ CISPO** 的统一数学对照；深入推导 **在线策略蒸馏（OPD / OPSD）** 的逆向 KL 稠密词元信用分配与算力优势；重点剖析 **Search-R1 / ReTool / ToolRL** 多轮工具交织 RL 中的严格观察 **Loss Masking（`mask=0`）** 不变量与五类奖励作弊防线。

- **进入专题**：[阅读专题三全文 →](frontier/agentic-rl-opd.md) · **动手实验**：[白盒子实战实验指南（Lab 02 / Lab 07）](labs-guide.md)

### 4. [专题四：现代推理引擎架构与低门槛微调部署](frontier/inference-and-finetuning.md)

从 **Roofline 屋顶线模型**与精确 KV Cache 显存公式出发，讲透 Prefill 计算受限与 Decode 访存受限的物理分化及权重/KV 带宽拐点；逐层拆解 **PagedAttention（页表 + Copy-on-Write）**、**RadixAttention（基数树 + 引用计数 + 叶节点 LRU）**、**Continuous Batching + Chunked Prefill** 与 **Prefill–Decode（PD）分离**；系统对比 **BF16 / FP8 / INT8 / INT4 / NVFP4** 量化粒度与有效位宽，并给出解析显存账本与 **Unsloth / LLaMA-Factory / TRL / FSDP2 / Megatron / Ollama / vLLM / SGLang** 选型矩阵。

- **进入专题**：[阅读专题四全文 →](frontier/inference-and-finetuning.md) · **动手实验**：[白盒子实战实验指南（Lab 01 / Lab 03 / Lab 06）](labs-guide.md)

### 5. [专题五：生产级全栈 RAG 架构与评测闭环](frontier/fullstack-rag.md)

告别脆弱的「向量库 + Top-K」：完整呈现「版面感知解析与表格保真 → 语义/父子分块 → **Contextual Retrieval** → **BM25 + 双编码器混合召回** → **RRF 倒数排名融合** → **Cross-Encoder / 晚交互 MaxSim 精排** → 有据引文与拒答门控」全链路；横向权衡 **Naive / Hybrid+Rerank / GraphRAG / Agentic RAG / Multimodal RAG（ColPali）** 五代范式，并建立 `Recall@K`、`MRR`、`NDCG@K`、忠实度、引文精确率/召回率与 L1–L5 分层错误归因闭环。

- **进入专题**：[阅读专题五全文 →](frontier/fullstack-rag.md) · **动手实验**：[白盒子实战实验指南（Lab 04）](labs-guide.md)

### 6. [专题六：具身智能与世界模型工程工具链](frontier/embodied-vla-toolchain.md)

衔接第 76–79 章理论与真实机器人栈：拆解 $SE(3)$ 刚体运动学、阻尼最小二乘 IK、6D 旋转表示与 **ROS 2** 多频实时控制环（QoS 与端到端延迟预算 $\tau_{\mathrm{e2e}}$）；梳理遥操作数据卫生、**LeRobot**（Parquet + MP4 + `stats.json`）标准格式与 **LIBERO / SimplerEnv** 仿真基准；深度对比 **ACT、Diffusion Policy、OpenVLA、SmolVLA、$\pi_0$（流匹配 VLA）与动作条件世界模型** 六类范式，并逐项剖析 Sim2Real 四大鸿沟与硬件安全防线。

- **进入专题**：[阅读专题六全文 →](frontier/embodied-vla-toolchain.md) · **动手实验**：[白盒子实战实验指南（Lab 08）](labs-guide.md)

---

## 配套实战与导读入口

- **零 GPU 动手验证**：阅读 [**白盒子实战实验指南**](labs-guide.md)（解释什么是白盒子实验、拆解全部 8 个纯 Python 脚本与实测输出，教你亲手改参数触发不变量失效）。
- **环境配置与学习路线**：前往 [快速上手、环境准备与符号速查](getting-started.md) · [按研究方向划分的学习路线](learning-paths.md) · [完整目录](contents.md)。
