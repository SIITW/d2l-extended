# labs/ — 零 GPU 纯 Python 白盒子实验

本目录提供 **8 个完全独立、仅依赖 Python 3.10+ 标准库**的白盒子实验，不依赖 PyTorch、GPU、网络下载或任何私有 `d2l` 包。每个脚本都在约 140–360 行内手写最核心的算法与系统数据结构，并内置 `self_test()` 数学/状态机断言，在任意笔记本 CPU 上一两秒内跑完。

> **什么是「白盒子实验」？**
> 现代大模型与机器人框架（PyTorch / PEFT / vLLM / SGLang / TRL / LeRobot）就像外壳焊死的精密手表——调用一行 API 就能跑，但内部齿轮怎么啮合全被藏在黑盒里。**白盒子实验就是把外壳拧开**：不拼显存、不伪造 GPU 训练曲线，而是在小维度、可精确复算的透明环境里亲手验证**数学不变量**与**系统数据结构**（例如 KV Cache 与全量前向误差 `< 1e-12`、释放后零物理块泄漏、工具返回词元梯度恒等于 `0.0`、离群值下分组量化把 MSE 砍掉 7 倍以上）。
>
> - **与 [`notebooks/`](../notebooks/README.md) 的区别**：`notebooks/` 是从全书 87 章正文自动抽取的代码阅读参考版（未预执行，部分单元需上下文、GPU 或原书 `d2l` 辅助接口）；**零门槛动手起步，请优先运行本目录的 `labs/`**。
> - **完整原理精讲、终端数字逐项解读与「改参数小实验」推荐**：请直接阅读网站渲染版 [**白盒子实战实验指南**](../docs/labs-guide.md)。

## 全部 8 个实验清单

| 实验脚本 | 对应章节 | 拆解的核心机制 | Built-in 验证不变量 |
|---|---|---|---|
| [`01_mini_bpe_and_attention.py`](01_mini_bpe_and_attention.py) | [第 10 章](../docs/part03-sequences-attention/chapter10/README.md)、[第 11 章](../docs/part03-sequences-attention/chapter11/README.md)、[第 28 章](../docs/part09-language-models/chapter28/README.md)、[第 30 章](../docs/part09-language-models/chapter30/README.md) | 字节级 BPE 训练/编解码 + 因果分组查询注意力（GQA）与增量 KV Cache | 无损往返编解码（含中文/Emoji）；全量 prefill 与逐步 KV 解码误差 `< 1e-12`；严格因果性 |
| [`02_grpo_rlvr_verifier.py`](02_grpo_rlvr_verifier.py) | [第 35 章](../docs/part11-preference-verification/chapter35/README.md)、[第 36 章](../docs/part11-preference-verification/chapter36/README.md)、[第 44 章](../docs/part13-agents-reasoning/chapter44/README.md) | 严格末尾 `\boxed{...}` 有理数验证器 + GRPO / Leave-One-Out / DAPO（Clip-Higher + 动态采样） | 拒绝多方框/尾随文本/非法格式；组内优势零和；过滤全对/全错零方差组；非对称裁剪 |
| [`03_radix_kv_scheduler.py`](03_radix_kv_scheduler.py) | [第 38 章](../docs/part12-compression-inference/chapter38/README.md)、[第 39 章](../docs/part12-compression-inference/chapter39/README.md) | Mini-SGLang 核心调度：RadixAttention 前缀树（引用计数 + LRU 驱逐）+ 分页 KV 块池 + 分块预填充 | 共享前缀复用省 44% 预填充；高压按 LRU 安全驱逐空闲叶；释放后 `0/6` 零块泄漏 |
| [`04_hybrid_rag_pipeline.py`](04_hybrid_rag_pipeline.py) | [第 29 章](../docs/part09-language-models/chapter29/README.md)、[第 42 章](../docs/part13-agents-reasoning/chapter42/README.md) | 滑动窗口分块 + BM25 稀疏检索 + 哈希 3-gram 余弦稠密检索 + RRF 融合 + 引文归属与 Recall@K / MRR | Hybrid RRF 召回与排序闭环评测；抽取式引文可回溯到原始 `doc_id#chunk_id` |
| [`05_context_agent_harness.py`](05_context_agent_harness.py) | [第 41 章](../docs/part13-agents-reasoning/chapter41/README.md)、[第 42 章](../docs/part13-agents-reasoning/chapter42/README.md)、[第 43 章](../docs/part13-agents-reasoning/chapter43/README.md)、[第 45 章](../docs/part13-agents-reasoning/chapter45/README.md) | 窄接口 JSON 校验 + Mock MCP 生命周期 + 上下文分层（静态 L1 前缀 + 观察掩码）+ Trace 审计 | 拒绝重复键/布尔伪装整数/越界值/未授权工具；L1 前缀哈希跨轮不变；旧日志自动折叠 |
| [`06_lora_and_quantization.py`](06_lora_and_quantization.py) | [第 34 章](../docs/part11-preference-verification/chapter34/README.md)、[第 37 章](../docs/part12-compression-inference/chapter37/README.md) | 纯 Python LoRA（$W_0 x + \frac{\alpha}{r} B A x$ 冻结训练与无损合并）+ INT8/INT4 整张量 vs 分组、对称 vs 非对称量化 | `B=0` 零偏差；解析梯度吻合有限差分；`W0` 零变动；合并误差 `< 1e-12`；分组量化降离群值 MSE > 7 倍 |
| [`07_opd_and_tool_rl_masking.py`](07_opd_and_tool_rl_masking.py) | [第 35 章](../docs/part11-preference-verification/chapter35/README.md)、[第 36 章](../docs/part11-preference-verification/chapter36/README.md)、[第 41 章](../docs/part13-agents-reasoning/chapter41/README.md) | Agentic RL 多轮工具轨迹 Loss Masking + 在线策略蒸馏（OPD / OPSD 词元级逆向 KL vs 稀疏二值奖励） | 工具观察 `mask=0` 梯度恒 0；复现第 41.4.2 节未掩码 `+0.20` 虚假梯度；OPD 稠密信用分配与零掩码不变性 |
| [`08_embodied_vla_control_loop.py`](08_embodied_vla_control_loop.py) | [第 76 章](../docs/part19-world-models-embodied/chapter76/README.md)–[第 79 章](../docs/part19-world-models-embodied/chapter79/README.md) | 2D 桌面搬运物理仿真（观测延迟 + 噪声 + 中途托盘移位）：开环 vs 朴素闭环 vs 延迟补偿动作分块（ACT 时序集成） | 指数权重归一；无噪延迟补偿零误差；理想世界三者均 100%；扰动下动作分块成功率与平滑度显著领先 |

## 一键运行

在仓库根目录执行（无需安装任何第三方包）：

```bash
python3 labs/01_mini_bpe_and_attention.py
python3 labs/02_grpo_rlvr_verifier.py
python3 labs/03_radix_kv_scheduler.py
python3 labs/04_hybrid_rag_pipeline.py
python3 labs/05_context_agent_harness.py
python3 labs/06_lora_and_quantization.py
python3 labs/07_opd_and_tool_rl_masking.py
python3 labs/08_embodied_vla_control_loop.py
```

## 边界说明与延伸阅读

- **教学定位**：本目录聚焦机制透明化与数学不变量验证，并非训练框架或线上推理服务，不包含任何虚构的 GPU 训练曲线或大模型跑分。
- **详细导读**：查看 [白盒子实战实验指南](../docs/labs-guide.md)，获取每个实验的屏幕数字解读与可动手修改的参数清单。
- **进阶落地**：准备在真实 GPU 集群上运行训练、推理或机器人工具链，请阅读 [快速上手与环境准备](../docs/getting-started.md) 与 [前沿工程专题](../docs/frontier-engineering.md)。
