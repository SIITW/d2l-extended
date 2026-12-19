# 前沿工程专题与实践对照

本书 87 章已经奠定了系统的数学原理与机制基础。本页面向**工程落地与前沿复现**，补充 6 个在开源社区（包括 Datawhale 系列热门实践教程与 2025–2026 主流框架）中高度关注、而教材正文偏重原理推演的主题，并给出**对应章节回查入口**与**零 GPU 白盒子实验**。

> **说明**：本页为工程概念梳理与选型对照，不虚构任何 GPU 训练曲线或榜单实测数字。

## 1. 上下文工程（Context Engineering）与 Prompt Caching

过去人们强调「提示词工程」（写好一条指令）；进入多轮工具调用、长文档与多智能体阶段后，核心瓶颈转向**上下文工程**：在有限窗口和预算下，决定**每一步把什么信息放进模型可见上下文、以什么顺序摆放、何时压缩或丢弃**。

### 推荐上下文分层（面向 KV Prefix 缓存友好）

| 层级 | 内容 | 变化频率 | 缓存与工程策略 |
|---|---|---|---|
| **L1 静态前缀** | 系统指令、安全约束、输出协议、工具定义（JSON Schema） | 几乎不变 | 固定字段顺序、禁止插入动态时间戳，最大化命中 Prefix Cache / Prompt Caching |
| **L2 会话约束** | 用户角色、任务目标、已确认的权限边界 | 单任务内不变 | 置顶保留，压缩摘要时绝不丢失 |
| **L3 外部证据** | RAG 检索片段、代码文件切片、结构化记忆摘要 | 按需更新 | 附来源 ID 与版本；按相关性排序，避免塞满无关段落引发注意力稀释 |
| **L4 近期轨迹** | 最近 `k` 轮助手思考、工具调用与原始观察 | 每轮追加 | 完整保留原始细节，保证局部因果连贯 |
| **L5 历史压缩区** | 较早的工具输出与冗长日志 | 随长度触发 | **观察掩码（Observation Masking）**：保留调用摘要、掩去过期大体积正文，或异步生成结构化检查点 |

- **常见失效模式（Context Rot）**：把每轮动态检索或上万字工具日志插在系统提示之前，不仅导致 KV 缓存全部失效（延迟与费用飙升），还会让模型在长程任务中遗忘初始约束。
- **相关章节**：[第 28 章 使用预训练语言模型](part09-language-models/chapter28/README.md) · [第 39 章 推理服务系统](part12-compression-inference/chapter39/README.md) · [第 42 章 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md)
- **动手实验**：[`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py)（含不可变前缀校验、观察掩码与预算裁剪自测）。

## 2. Agent Harness、协议（MCP / A2A）、Skills 与 Coding / GUI Agent

在真实生产中，**智能体 = 模型 + Harness（运行框架与护栏）**。同样一个基座模型，Harness 决定了它的稳定性、安全边界与调试效率：

```mermaid
flowchart LR
    U["用户任务与权限"] --> H["Agent Harness<br/>(上下文/预算/审计)"]
    H --> M["LLM 推理"]
    M -->|"结构化调用"| G{"窄接口校验 &<br/>权限/人机审批"}
    G -->|"允许"| T["Tools / MCP Servers<br/>(沙盒隔离执行)"]
    G -->|"拒绝/超限"| H
    T -->|"观察 + Trace"| H
    H --> S["Skills 按需加载<br/>(SKILL.md 渐进披露)"]
    S --> H
```

### Tools vs MCP vs Skills vs Subagents

| 概念 | 职责定位 | 上下文成本 | 典型适用场景 |
|---|---|---|---|
| **Tool（函数工具）** | 原子动作接口（读文件、查 SQL、执行代码） | 工具描述随每次请求常驻 | 单应用内部确定性操作 |
| **MCP（Model Context Protocol）** | 标准化的工具/资源发现与调用协议（JSON-RPC 2.0） | 工具多时需按需检索或分层暴露 | 跨应用复用外部服务与数据源 |
| **Agent Skills（`SKILL.md`）** | 封装领域SOP、脚本与参考规范，按触发条件**渐进式披露** | 启动只加载元信息，命中才读全文 | 代码审查、报告生成、复杂工程工作流 |
| **Subagent（子智能体）** | 拥有独立上下文窗口的任务委派单元 | 不污染主会话历史，只返回压缩结论 | 广域代码调研、并行审查、隔离长轨迹 |

### 生产级 Harness 必备要素与前沿形态

1. **安全与可控性**：窄接口 JSON Schema 校验（拒绝重复键/布尔伪装整数/越界值）、危险操作 `interrupt` 人机审批、文件与网络沙盒隔离。
2. **可观测性与恢复**：结构化 Trace（每步输入哈希、工具参数、耗时、错误码）、断点续跑、工具超时幂等查询与预算熔断。
3. **前沿分支**：
   - **Coding Agent（如 SWE-bench / Claude Code 范式）**：核心闭环是「检索代码 → 最小 diff 编辑 → 运行测试/类型检查 → 读取报错迭代修复」，关键在于精准上下文定位与验证反馈。
   - **GUI / Browser Agent（Computer Use）**：通过截图/DOM/无障碍树感知界面，输出点击/输入/滚动动作，重点挑战是状态延迟、视觉定位误差与高风险不可逆动作拦截。
   - **A2A（Agent2Agent）**：面向跨组织、跨框架智能体的任务协商与状态同步协议（与 MCP 的「智能体 ↔ 工具」形成互补）。

- **相关章节**：[第 41 章 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) · [第 43 章 多智能体协作](part13-agents-reasoning/chapter43/README.md) · [第 45 章 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md)
- **动手实验**：[`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py)。

## 3. Agentic RL 与在线策略蒸馏（GRPO / DAPO / GSPO / OPD）

在数学证明、代码生成与多轮工具调用等**结果可验证**任务上，后训练从传统 RLHF 演进到了 RLVR 与在线蒸馏家族：

| 方法 | 核心机制 | 解决什么痛点 |
|---|---|---|
| **PPO** | 独立 Critic 估计价值函数 + 词元级比率裁剪 | 通用稳健，但大模型下额外维护 Critic 显存与调参成本高 |
| **GRPO** | 同题采样 `K` 条轨迹，用组内均值/标准差计算优势（无 Critic） | 大幅降低显存开销，成为 RLVR 默认基线 |
| **DAPO** | **Clip-Higher**（放宽上界鼓励低概率好轨迹）+ **Dynamic Sampling**（过滤全对/全错零方差组）+ 词元级损失聚合 + 过长惩罚 | 缓解 GRPO 熵坍缩、零梯度浪费与长回答长度偏差 |
| **GSPO** | 将重要性采样比率与裁剪从词元级提升至**序列级** | 降低长序列与 MoE 模型下的比率方差，提升训练稳定性 |
| **OPD / OPSD** | **在线策略蒸馏（On-Policy Distillation）**：由当前学生策略采样轨迹，用教师模型（或带特权信息的自身教师）在学生访问状态上计算逆向 KL | 解决二值终局奖励信息过稀、长程信用分配困难与 SFT 分布偏移/能力遗忘 |

### 多轮工具交织 RL（Search-R1 / ReTool / ToolRL）

- **关键工程点**：执行器返回的检索文本或沙盒报错**必须做 Loss Mask（不计算策略梯度）**，只对模型自己生成的推理与工具调用词元更新权重；同时区分格式奖励、解析成功率与最终任务正确率，防止奖励作弊（Reward Hacking）。
- **相关章节**：[第 35 章 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) · [第 36 章 蒸馏与推理](part11-preference-verification/chapter36/README.md) · [第 44 章 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md)
- **动手实验**：[`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py)（含严格 `\boxed{}` 有理数验证器、GRPO/LOO 优势与 DAPO 动态采样/Clip-Higher 自测）。

## 4. 推理引擎架构（vLLM / SGLang）与微调部署选型

### 现代 LLM 推理引擎核心模块

1. **PagedAttention（vLLM）**：借鉴操作系统虚拟内存分页，将每个请求的 KV Cache 拆成固定大小物理块，消除预分配碎片并支持灵活的 Copy-on-Write。
2. **RadixAttention（SGLang）**：用**基数树（Radix Tree）**组织历史请求的 KV 前缀块，配合引用计数与 LRU 驱逐，在多轮对话、系统提示共享、Agent 树搜索中直接复用前缀计算。
3. **Continuous Batching + Chunked Prefill**：按迭代步动态插入/完成请求；把长提示预填充拆块与解码请求混排，避免长请求阻塞尾延迟（TTFT / TPOT）。
4. **Prefill–Decode（PD）分离**：预填充偏计算受限，解码偏访存带宽受限；分离部署到不同实例/池可按算力与带宽分别扩缩容。

### 主流开源微调与部署工具选型

| 阶段 / 目标 | 常用工具 | 定位与特点 |
|---|---|---|
| 轻量单卡 / 快速 LoRA·QLoRA | **Unsloth**、**LLaMA-Factory** | 显存友好、开箱支持常见开源模型（Qwen / DeepSeek / Llama）与可视化配置 |
| 标准化 SFT / DPO / GRPO 实验 | **TRL**、**OpenRLHF**、**verl** | 从单机研究（TRL）到大规模分布式 RLVR（verl / OpenRLHF）的阶梯 |
| 大规模预训练与多机并行 | **PyTorch FSDP2**、**DeepSpeed**、**Megatron-LM** | 覆盖数据并行、张量/流水线/上下文与专家并行 |
| 本地与个人设备部署 | **Ollama**、**llama.cpp**、**MLX** | CPU / Apple Silicon / 消费级显卡零门槛拉起量化模型 |
| 高并发生产推理服务 | **vLLM**、**SGLang** | 支持连续批处理、Paged/Radix KV 缓存、FP8/NVFP4 量化与结构化输出 |

- **相关章节**：[第 32 章 训练与推理硬件](part10-hardware-parallel/chapter32/README.md) · [第 33 章 超越单节点的并行](part10-hardware-parallel/chapter33/README.md) · [第 34 章 微调](part11-preference-verification/chapter34/README.md) · [第 37–39 章 压缩与推理服务](part12-compression-inference/chapter39/README.md)
- **动手实验**：[`labs/03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py)（模拟 RadixAttention 前缀树、引用计数、LRU 驱逐与分页 KV 调度）。

## 5. 生产级全栈 RAG 架构与评测闭环

纯「向量库 + Top-K」在真实文档库上往往召回不全或张冠李戴。工程落地一般按以下流水线逐层加固：

```mermaid
flowchart LR
    D["文档解析<br/>(版面/表格/OCR)"] --> C["分块与上下文增强<br/>(父子块/标题路径)"]
    C --> S["稀疏检索 BM25"]
    C --> V["稠密向量检索"]
    S --> F["RRF 混合融合"]
    V --> F
    F --> R["Cross-Encoder 重排"]
    R --> G["引文归属与生成"]
    G --> E["评测闭环<br/>Recall@K / MRR / 忠实度"]
```

- **进阶变体按需选型**：
  - **Contextual Retrieval**：入库前给每个分块补一段所属文档/章节摘要，降低孤立分块歧义；
  - **GraphRAG**：适合跨多文档实体关系、全局主题归纳类问题（但建图与更新成本更高）；
  - **Agentic RAG**：允许模型先改写查询、判断是否继续多跳检索、在证据不足时主动拒答；
  - **多模态 RAG**：面向图表、扫描件、幻灯片与工程图纸的视觉页面检索（如晚交互多向量方案）。
- **相关章节**：[第 29 章 编码器、嵌入与检索](part09-language-models/chapter29/README.md) · [第 42 章 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md)
- **动手实验**：[`labs/04_hybrid_rag_pipeline.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py)（纯 Python 滑动分块 + BM25 + 哈希余弦稠密检索 + RRF 融合 + Recall@K / MRR 评测）。

## 6. 具身智能与世界模型工程工具链

本书第 76–79 章用简化二维模型讲清了闭环控制、部分可观测与 VLA 联合编码；进入真实机器人工程时，通常衔接如下开源工具栈：

| 层次 | 常见开源生态与基准 | 关注核心问题 |
|---|---|---|
| **通信与控制中间件** | **ROS 2**、运动学/逆运动学与导纳力控 | 传感器时间戳对齐、多频率控制环与急停安全 |
| **数据采集与遥操作** | **LeRobot**（低成本双臂/示教数据格式与训练框架） | 视觉-本体状态同步、动作块频率与数据清洗 |
| **仿真评测基准** | **LIBERO**、**SimplerEnv** | 跨任务泛化评估、相机视角/材质域随机化 |
| **策略模型谱系** | **ACT** → **Diffusion Policy** → **OpenVLA / SmolVLA** → **π₀（Flow-Matching VLA）** | 动作空间离散词元 vs 连续流匹配、多峰动作分布与高频推理延迟 |
| **具身世界模型** | 动作条件潜在/视频世界模型 | 想象规划、闭环仿真数据合成与长程误差累积 |

- **相关章节**：[第 76 章 世界模型（一）](part19-world-models-embodied/chapter76/README.md) · [第 77 章 世界模型（二）](part19-world-models-embodied/chapter77/README.md) · [第 78 章 世界模型（三）](part19-world-models-embodied/chapter78/README.md) · [第 79 章 具身智能与 VLA](part19-world-models-embodied/chapter79/README.md)
