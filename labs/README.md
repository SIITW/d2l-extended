# labs/ — 零 GPU 纯 Python 白盒子实验

本目录提供 **5 个完全独立、仅依赖 Python 3.10+ 标准库**的白盒子实验，不依赖 PyTorch、GPU、网络下载或任何私有 `d2l` 包。每个脚本都内置 `self_test()` 断言与清晰的终端输出，用于把本书最核心的 5 项现代大模型与智能体机制跑通并验证数学不变量。

## 实验清单

| 实验脚本 | 对应章节 | 核心内容 | Built-in 验证不变量 |
|---|---|---|---|
| [`01_mini_bpe_and_attention.py`](01_mini_bpe_and_attention.py) | 第 10、11、28、30 章 | 字节级 BPE 训练/编解码 + 因果分组查询注意力（GQA）与 KV Cache 增量解码 | 无损往返编解码（含中文/Emoji）；全量 prefill 与逐步 KV 解码数值误差 `< 1e-12` |
| [`02_grpo_rlvr_verifier.py`](02_grpo_rlvr_verifier.py) | 第 35、36、44 章 | 严格末尾 `\boxed{...}` 有理数验证器 + GRPO / Leave-One-Out / DAPO（Clip-Higher + 动态采样）损失 | 拒绝多方框/尾随文本/非法格式；组内优势零和；全对/全错零方差组过滤；非对称裁剪 |
| [`03_radix_kv_scheduler.py`](03_radix_kv_scheduler.py) | 第 38、39 章 | Mini-SGLang 核心调度：RadixAttention 前缀树（引用计数 + LRU 驱逐）+ 分页 KV 块池 + 分块预填充连续批处理 | 前缀缓存命中复用；释放后零块泄漏；高并发内存紧张时按 LRU 安全驱逐 |
| [`04_hybrid_rag_pipeline.py`](04_hybrid_rag_pipeline.py) | 第 29、42 章 | 滑动窗口分块 + BM25 稀疏检索 + 哈希 n-gram 余弦稠密检索 + RRF 融合 + 引文核验与 Recall@K / MRR 评测 | Hybrid RRF 召回与排序质量不劣于单路检索；抽取式引文可回溯到原始分块 |
| [`05_context_agent_harness.py`](05_context_agent_harness.py) | 第 41、42、43、45 章 | 窄接口 JSON Schema 校验 + 模拟 MCP 服务器 + 上下文分层预算管理（保护静态前缀 + 观察掩码）+ 重试循环与 Trace 审计 | 拒绝重复键/布尔伪装整数/越界值；系统前缀哈希跨轮不变；多步工具调用闭环与 Trace 完整 |

## 一键运行

在仓库根目录执行：

```bash
python3 labs/01_mini_bpe_and_attention.py
python3 labs/02_grpo_rlvr_verifier.py
python3 labs/03_radix_kv_scheduler.py
python3 labs/04_hybrid_rag_pipeline.py
python3 labs/05_context_agent_harness.py
```

> 说明：本目录为教学型白盒子实现，旨在帮助读者无需算力即可理解算法不变量与系统数据结构；生产环境与大规模 GPU 实验请参考 [快速上手与环境准备](../docs/getting-started.md) 与 [前沿工程专题](../docs/frontier-engineering.md)。
