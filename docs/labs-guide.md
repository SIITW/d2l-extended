# 白盒子实战实验指南（零 GPU 纯 Python）

如果你读完 Transformer、GRPO、RadixAttention、LoRA 量化、Agentic RL 或具身动作分块的数学推导后，心里仍有一种「公式都认识，但拆成代码到底怎么转？」的隔膜感，这 **8 个零 GPU 纯 Python 白盒子实验**就是为你准备的。

本页讲清楚三件事：**什么是白盒子实验、为什么零 GPU 也能吃透前沿大模型核心机制、以及全部 8 个实验的逐一拆解与屏幕输出精读**。

---

## 1. 什么是「白盒子实验」？

把现代深度学习框架（PyTorch、vLLM、SGLang、TRL、PEFT、LeRobot）想象成一块外壳焊死的精密机械表：你调用 `get_peft_model()`、`vllm.LLM.generate()` 或 `GRPOTrainer.train()`，几行代码就能跑出结果，但内部究竟怎样把 KV Cache 分页、工具返回怎样在梯度里清零、LoRA 分支如何无损并回基座权重，全被 CUDA 核函数与几十层工程抽象藏进了「黑盒子」里。

**白盒子实验（White-Box Labs）就是把表壳拧开，把最关键的几颗齿轮摊在桌上**：

- **零外部依赖**：全部 8 个脚本仅使用 **Python 3.10+ 标准库**（`math`、`random`、`collections`、`dataclasses`、`fractions`、`hashlib`、`json`、`re`），不装 PyTorch，不连外网，不依赖私有 `d2l` 包，也不挑显卡，任意笔记本 CPU 一秒内跑完。
- **自带数学卡尺（`self_test()`）**：每个脚本不只「打印点东西看看」，而是内置严格的 `assert` 断言，把算法最核心的**数学不变量**与**系统状态机约束**写成可执行检验（例如 `max |full - cached| < 1e-12`、释放后零物理块泄漏、工具观察词元梯度恒等于 `0.0`）。
- **鼓励亲手弄坏它**：最快的理解方式不是只看它输出 `OK`，而是改掉脚本里的一行逻辑（比如删掉 Loss Mask、把 LoRA 初始矩阵 `B` 改成非零、把量化分组关闭），亲眼看哪个断言当场炸掉、误差暴涨多少倍。

### `labs/` 与 `notebooks/`、生产级框架的区别

| 维度 | `labs/`（白盒子实战实验，8 个脚本） | [`notebooks/`](https://github.com/SIITW/d2l-extended/tree/main/notebooks)（正文配套笔记本，87 章） | 生产级 GPU 框架（vLLM / TRL / Unsloth 等） |
|---|---|---|---|
| **核心定位** | 拆开黑盒看齿轮：验证**数学不变量**与**核心数据结构** | 从教材正文自动抽离的代码阅读参考版 | 面向大规模训练与高并发线上服务 |
| **运行门槛** | **零依赖、零 GPU**，任意 Python 3.10+ 直接运行 | 未预执行；部分单元依赖上下文、数据集、GPU 或原书 `d2l` 辅助接口 | 需 CUDA / Apple Silicon、大量显存与完整依赖栈 |
| **代码规模** | 每个脚本约 140–360 行，单文件一眼看全 | 随章节篇幅展开，侧重配合正文段落阅读 | 数万至数十万行，包含分布式通信与底层算子融合 |
| **最适合何时用** | 读完一章想**立刻动手摸透核心机制** | 边读正文边对照公式与 PyTorch 写法 | 机制已吃透，准备在真实模型与数据集上跑实验或部署 |

---

## 2. 为什么零 GPU + 纯标准库也能学懂前沿大模型核心？

很多人误以为「没有 8 张 H100，就只能背概念、没法动手学大模型」。其实深度学习实践里有两类完全不同的问题：

1. **规模与算力问题**：70B 模型在 10 万亿词元上训练多久收敛、FP8 核函数在 H100 Tensor Core 上能压出多少 tokens/s。这类问题确实离不开 GPU 集群。
2. **机制与不变量问题**：算法背后的恒等式、梯度结构、缓存状态机与控制稳定性。这类问题**与矩阵有多大、跑在 CPU 还是 GPU 上完全无关**。

看看下面四个例子，它们在 16 维小向量、几百个权重或 40 轮 2D 物理仿真里暴露出的本质，与千亿模型集群完全一致：

- **增量 KV Cache 等价性**（Lab 01）：只要因果掩码与分组头索引写对，全量预填充和逐步增量解码在双精度下误差必小于 $10^{-12}$；写错一个位置索引，16 维矩阵照样当场暴露。
- **Agentic RL 的观察掩码漏洞**（Lab 07）：把工具返回的文本忘加 `mask=0` 后，策略梯度就会多出虚假偏差项，诱使模型去「幻想工具返回了好结果」而非「选对查询」。在 12 条叶子的精确决策树上，你能直接算出这个虚假梯度精确等于 `+0.20`，比在多卡训练日志里猜掉点原因清楚一万倍。
- **RadixAttention 缓存安全**（Lab 03）：前缀树复用怎样靠引用计数保护正在解码的请求不被驱逐、LRU 怎样在内存吃紧时只驱逐空闲叶子并做到零物理块泄漏，本质是纯数据结构与资源管理不变量。
- **离群值量化与具身延迟振荡**（Lab 06、08）：512 个权重里只要掺进 2 个离群值，整张量 INT4 量化的均方误差就会被瞬间拉爆，改成 `group_size=32` 的分组量化立刻下降 7 倍以上；2D 桌面搬运里只要加 2 步观测延迟，朴素闭环控制器就会反复超调脱靶，而前向延迟补偿 + 动作分块时序集成能把成功率从 5% 拉到 100%。

```mermaid
flowchart LR
    A["1. 精读教材章节<br/>建立公式与直觉"] --> B["2. 运行 labs/ 白盒子<br/>验证数学与系统不变量"]
    B --> C["3. 修改关键参数<br/>亲手触发失败与误差暴涨"]
    C --> D["4. 迁移到 GPU 生态<br/>vLLM / SGLang / TRL / LeRobot"]
```

---

## 3. 坦诚说明边界

为了避免误解，这组白盒子实验的边界必须说在前面：

- **不是训练或上线框架**：纯 Python 循环没有 BLAS 或 GPU 加速，只运行小维度玩具规模（例如 `d_model=16`、512 个权重、40 轮 2D 仿真），不要拿来训练真实大模型或充当生产服务。
- **绝不伪造 GPU 曲线或榜单分数**：下文展示的全部运行输出均由本机 CPU 真实执行脚本产生，没有任何虚构的训练 loss 曲线或大模型评测跑分。
- **剥离外围、直击核心**：例如用字符 3-gram 哈希向量模拟稠密检索、用内存中的 Mock MCP 代替网络通信，目的是把读者注意力 100% 集中在 RRF 融合、JSON-RPC 生命周期、窄接口校验等结构性本质上。准备迁移到真实 GPU 环境时，请查阅 [快速上手与环境准备](getting-started.md) 和 [前沿工程专题](frontier-engineering.md)。

---

## 4. 一键运行全部 8 个实验

在仓库根目录执行（仅需 Python 3.10+，全部跑完通常不到 2 秒）：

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

### 8 个实验总览导航

| 实验 | 源码直达 | 对应章节 | 拆解的核心机制 | 内置验证的关键不变量 |
|---|---|---|---|---|
| **Lab 01** | [`01_mini_bpe_and_attention.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/01_mini_bpe_and_attention.py) | 第 10、11、28、30 章 | 字节级 BPE 分词 + 因果 GQA 与增量 KV Cache | 无损往返（含中文/Emoji）；全量与缓存误差 `< 1e-12`；严格因果性 |
| **Lab 02** | [`02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py) | 第 35、36、44 章 | 严格 `\boxed{...}` 有理数验证器 + GRPO / LOO / DAPO | 拒绝多框/尾随/非法格式；组优势零和；动态采样过滤；Clip-Higher 非对称裁剪 |
| **Lab 03** | [`03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py) | 第 38、39 章 | Mini-SGLang：RadixAttention 前缀树 + 分页 KV + 分块预填充 | 共享前缀复用省 44% 预填充；高压 LRU 驱逐；释放后 `0/6` 零块泄漏 |
| **Lab 04** | [`04_hybrid_rag_pipeline.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py) | 第 29、42 章 | 滑动分块 + BM25 + 哈希稠密向量 + RRF 融合 + 引文评测 | Recall@1 与 MRR 评测闭环；抽取式引文可回溯原分块 |
| **Lab 05** | [`05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py) | 第 41、42、43、45 章 | 窄接口 JSON 校验 + Mock MCP + 上下文分层与观察掩码 | 拒绝重复键/布尔伪装整数/越界；L1 前缀哈希跨轮不变；旧日志压缩 |
| **Lab 06** | [`06_lora_and_quantization.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py) | 第 34、37 章 | LoRA 零初始化/冻结训练/无损合并 + INT8/INT4 分组与非对称量化 | `B=0` 零偏差；解析梯度吻合有限差分；`W0` 零变动；合并误差 `< 1e-12`；分组量化降 MSE > 7 倍 |
| **Lab 07** | [`07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py) | 第 35、36、41 章 | Agentic RL 多轮工具 Loss Masking + 在线策略蒸馏（OPD） | `mask=0` 工具词元梯度恒 0；复现未掩码 `+0.20` 虚假梯度；OPD 稠密逆向 KL 定位错步 |
| **Lab 08** | [`08_embodied_vla_control_loop.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/08_embodied_vla_control_loop.py) | 第 76–79 章 | 2D 具身搬运仿真：开环 vs 朴素闭环 vs 延迟补偿动作分块（ACT） | 时序权重归一；无噪延迟补偿零误差；扰动下成功率从 0%/5% 升至 100% |

---

## 5. 全部 8 个白盒子实验逐一精讲

### Lab 01：字节级 BPE 分词与因果 GQA 增量 KV Cache

- **源码**：[`labs/01_mini_bpe_and_attention.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/01_mini_bpe_and_attention.py)
- **对应章节**：[第 10 章 注意力](part03-sequences-attention/chapter10/README.md) · [第 11 章 Transformer](part03-sequences-attention/chapter11/README.md) · [第 28 章 使用预训练语言模型](part09-language-models/chapter28/README.md) · [第 30 章 语言模型的数据](part09-language-models/chapter30/README.md)
- **拆解了什么核心机制**：现代大模型文本入口的**字节级 BPE（Byte-level BPE）**为什么能做到「零未知词（OOV）、连中文和 Emoji 都能无损还原」，以及推理加速最核心的**分组查询注意力（GQA）+ 增量 KV Cache**为什么能在不重复算历史键/值的前提下，和整段前向得到逐比特几乎完全一致的输出。
- **关键代码思路**：
  - `ByteBPE` 从 256 个单字节基础词表起步，反复统计相邻词元对频次并用 `_merge_once()` 贪心合并；编码时严格按训练好的 `self.merges` 顺序重放，解码时把字节串直接拼回 UTF-8。
  - `CausalGQA` 用 `group_size = num_q_heads // num_kv_heads` 将多个查询头映射到同一键值头（`kvh = h // self.group_size`），并同时实现整段预填充 `forward_full()` 与逐词元追加缓存的 `step_cached()`。
- **真实运行输出与逐项解读**：

```text
[Lab 01 OK] Byte-BPE + Causal GQA KV Cache
  BPE merges: 21, sample bytes: 48 -> tokens: 32 (lossless round-trip)
  GQA (H_q=4, H_kv=2, seq=10): max |full - cached| = 0.00e+00, causal diff = 0.00e+00
```

  - `BPE merges: 21`：在示例小语料上，频次 $\ge 2$ 的有效合并共进行了 21 轮（上限设 40，频次不足 2 时自动提前停止）。
  - `sample bytes: 48 -> tokens: 32 (lossless round-trip)`：含英文、中文与火箭 Emoji 的 48 字节字符串被压成 32 个词元，且 `decode(encode(sample)) == sample` 严格无损。
  - `max |full - cached| = 0.00e+00`：4 个查询头共享 2 个键值头、长度 10 的序列上，整段前向与逐步 KV Cache 解码的最大绝对误差精确到双精度机器零（断言要求 `< 1e-12`）。
  - `causal diff = 0.00e+00`：把最后一个位置输入暴力加 `+10.0` 后，前面 9 个位置的输出纹丝不动，验证因果掩码无未来信息泄漏。
- **推荐小实验（改参数看看）**：
  1. 把 `CausalGQA.forward_full` 中第 124 行的 `range(t + 1)` 改成 `range(len(xs))`（撤掉因果掩码），立刻会触发 `Causality violated` 与 `KV cache mismatch` 两个断言。
  2. 把 `num_kv_heads` 改成 `1`（退化为 MQA）或 `4`（退化为标准 MHA），观察缓存份数变化但等价性不变量始终成立。

---

### Lab 02：严格 RLVR 数学验证器与 GRPO / LOO / DAPO 损失

- **源码**：[`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py)
- **对应章节**：[第 35 章 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) · [第 36 章 蒸馏与推理](part11-preference-verification/chapter36/README.md) · [第 44 章 智能体的搜索与自改进](part13-agents-reasoning/chapter44/README.md)
- **拆解了什么核心机制**：可验证奖励强化学习（RLVR）里的两大命门——**防作弊的严格解析验证器**（为什么必须用有理数精确比对且拒绝多方框/尾随文本），以及 **GRPO 组内相对优势、Leave-One-Out（RLOO）缩放、DAPO 动态采样与 Clip-Higher 非对称裁剪**的精确数学差异。
- **关键代码思路**：
  - `parse_terminal_boxed()` 用 `fractions.Fraction` 解析整数、小数、千分位和 `\frac{a}{b}`，且强制全文恰有一个位于末尾的 `\boxed{...}`，杜绝「连写两个答案蒙一个」或「末尾追加乱码」的奖励作弊。
  - `group_advantages()` 同一个函数支持 `grpo`（减均值除标准差）、`center`（仅中心化）和 `loo`（留一基线，精确等于中心化乘 $\frac{K}{K-1}$）。
  - `dapo_filter_groups()` 丢弃全对/全错零方差题组；`clipped_surrogate_token_loss()` 把上界 $\varepsilon_{\text{high}}=0.28$ 与下界 $\varepsilon_{\text{low}}=0.20$ 分离，展示 DAPO 如何放宽正向好轨迹的上升空间。
- **真实运行输出与逐项解读**：

```text
[Lab 02 OK] Strict RLVR Verifier + GRPO/LOO/DAPO Loss
  Verifier cases passed: 7/7
  GRPO (3/8 pass): pos_adv=+1.2910, neg_adv=-0.7746, sum=-2.22e-16
  Dynamic sampling kept 1/3 non-zero-variance groups
  Clip-Higher surrogate at ratio=1.25: PPO=1.20 vs DAPO=1.25
```

  - `Verifier cases passed: 7/7`：标准答案 `12` 下，`12`、`\frac{24}{2}`、`12.0` 均得 `1.0`；`1,000` 解析成功但得 `0.0`；多方框、尾随文字、`12 或 13` 全部直接判 `parse_ok=False`、`reward=0.0`。
  - `pos_adv=+1.2910, neg_adv=-0.7746, sum=-2.22e-16`：8 条采样里 3 对 5 错时，解析解精确为 $+\sqrt{5/3}\approx +1.2910$ 与 $-\sqrt{3/5}\approx -0.7746$，全组优势之和在浮点精度下为零。
  - `Dynamic sampling kept 1/3`：`[1,1,1]`（太简单）和 `[0,0,0]`（全不会）的组内优势全是 0、对策略梯度零贡献，动态采样只保留有区分度的 `[1,0,0,1]`。
  - `PPO=1.20 vs DAPO=1.25`：当新旧策略比率 $r=1.25$ 且优势为正时，对称 PPO（$\varepsilon=0.20$）已截死在 `1.20`，而 DAPO（$\varepsilon_{\text{high}}=0.28$）保留完整 `1.25` 梯度，缓解低概率好解的探索受阻。
- **推荐小实验（改参数看看）**：
  1. 在 `rewards = [1, 1, 1, 0, 0, 0, 0, 0]` 中改成只有 1 对 7 错（`[1] + [0]*7`），算出正向优势飙升到 $\sqrt{7}\approx +2.6458$，体会 GRPO 除以标准差后对「极难题」放大梯度的特性。
  2. 把 `eps_high` 改成 `0.20`，观察 `assert dapo_loss < sym_loss` 失败。

---

### Lab 03：Mini-SGLang 核心调度——RadixAttention 前缀树与分页 KV

- **源码**：[`labs/03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py)
- **对应章节**：[第 38 章 高效推理](part12-compression-inference/chapter38/README.md) · [第 39 章 推理服务系统](part12-compression-inference/chapter39/README.md)
- **拆解了什么核心机制**：把现代推理引擎（vLLM 的 **PagedAttention** 与 SGLang 的 **RadixAttention**）剥离出 CUDA 后最核心的调度骨架——物理 KV 块池怎样分配/回收、多请求共享系统前缀如何在基数树上命中复用、高并发显存紧张时为什么只能按 LRU 驱逐 `ref_count == 0` 的空闲叶节点，以及连续批处理怎样配合分块预填充（Chunked Prefill）混排请求。
- **关键代码思路**：
  - `BlockAllocator` 用固定容量队列管理物理块 ID（共 6 块，每块存 4 个词元）。
  - `RadixKVCache` 把提示词切成块级键挂进前缀树；请求进入时 `match_and_lock()` 对沿途节点加引用计数（pin 住防误删），请求生成完毕后 `unlock()` 归还计数；块池耗尽时 `_evict_one_leaf()` 只在「无子节点且 `ref_count == 0`」的叶子中挑最久未访问（最小 `last_access`）的节点驱逐。
  - `simulate_continuous_batching()` 在每个迭代步受 `chunk_budget` 限制推进预填充，同时让已完成预填充的请求并行逐词元解码。
- **真实运行输出与逐项解读**：

```text
[Lab 03 OK] RadixAttention Prefix Tree + Paged KV + Continuous Batching
  Prefix-shared batch: hits=4, misses=5, prefill tokens computed=20/36 (44% saved)
  Pressure test evictions: 3, blocks used after cleanup: 0/6
```

  - `hits=4, misses=5`：3 条请求长度各 12 词元（各 3 块），共享前 8 词元（2 块系统前缀）。`r1` 首次未命中 3 块；`r2` 和 `r3` 各自命中 2 块前缀（共 4 次 hit）、仅新分配 1 块尾部（共 2 次 miss，累计 5 次 miss）。一共只占 5 个物理块就跑完 3 条请求（不共享前缀需要 9 块，6 块池直接 OOM！）。
  - `prefill tokens computed=20/36 (44% saved)`：无缓存需算 $3\times 12=36$ 个预填充词元；复用前缀后只需算 $12+4+4=20$ 个，直接省下 44% 算力。
  - `Pressure test evictions: 3, blocks used after cleanup: 0/6`：随后再提交 2 条互不重叠的新请求（需 4 块），触发 3 次安全的 LRU 叶子驱逐；全部请求结束并清理空闲缓存后，已用块数回到精确 `0/6`（零泄漏）。
- **推荐小实验（改参数看看）**：
  1. 把 `num_blocks=6` 改成 `num_blocks=4`，重新运行会触发 `MemoryError("KV cache exhausted: all blocks actively pinned")`——直观体验并发下所有活跃块被引用计数锁死时的真实 OOM 边界。
  2. 把 `chunk_budget` 从 `6` 调小到 `2`，打印 `stats["steps"]`，观察分块预算更细时总迭代步数如何增长、单步预填充延迟峰值如何下降。

---

### Lab 04：纯 Python 混合检索 RAG 流水线与评测闭环

- **源码**：[`labs/04_hybrid_rag_pipeline.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py)
- **对应章节**：[第 29 章 编码器、嵌入与检索](part09-language-models/chapter29/README.md) · [第 42 章 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md)
- **拆解了什么核心机制**：拆解生产级 RAG 的完整五段流水线——中英混合分词与滑动窗口分块、**BM25 稀疏精确词项检索**、**稠密向量余弦检索**（用零依赖的确定性字符 3-gram 哈希投影演示向量空间检索结构）、**倒排秩融合（RRF）**、以及**可回溯引文归属 + Recall@K / MRR 定量评测闭环**。
- **关键代码思路**：
  - `BM25Index` 严格按标准 Okapi BM25 公式计算逆文档频率 $\mathrm{IDF}$ 与长度归一化词频饱和项（`k1=1.5, b=0.75`）。
  - `HashedDenseIndex` 用 `blake2b` 把字符 3-gram 映射到 128 维带符号单位向量（Feature Hashing），无需加载外部模型即可做余弦相似度排序。
  - `rrf_fuse()` 按经典公式 $\mathrm{RRF}(d)=\sum_i \frac{1}{k + \mathrm{rank}_i(d)}$（`k=60`）把量纲完全不同的 BM25 分数和余弦分数融合成统一排序。
- **真实运行输出与逐项解读**：

```text
[Lab 04 OK] Hybrid RAG Pipeline (BM25 + Hashed Dense + RRF)
  BM25   -> Recall@1=1.000, MRR=1.000
  Dense  -> Recall@1=1.000, MRR=1.000
  Hybrid -> Recall@1=1.000, MRR=1.000
  Citation grounding sample: [rlvr#c0] GRPO 通过同题采样多条回答计算组相对优势；DAPO 加入 Clip-Hi...
```

  - `Recall@1`（首位命中率）与 `MRR`（平均倒数排名）：在 6 条主题分明的小知识库评测集上，三路检索均将目标文档排到第 1 位（`1.000`）。
  - `Citation grounding sample: [rlvr#c0]`：展示抽取式引文归属如何将回答精确锚定回 `doc_id#chunk_id` 与原始文本，避免模型凭空编造来源。
- **推荐小实验（改参数看看）**：
  1. 在 `eval_set` 中加一条「口语改写但几乎不共享精确关键词」的查询（例如查 `"怎么把很长的历史输出遮住省缓存"`），再加一条「只含冷门缩写」的查询（例如 `"json-rpc"`），对比 BM25、Dense 与 RRF Hybrid 各自的排名互补现象。
  2. 把 `chunk_document` 的 `window=120` 调小到 `35`、`overlap=5`，观察把一句完整定义腰斩后，检索指标与引文完整度会如何劣化。

---

### Lab 05：上下文工程与 Agent Harness（Mock MCP + 窄接口校验）

- **源码**：[`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py)
- **对应章节**：[第 41 章 智能体与工具使用](part13-agents-reasoning/chapter41/README.md) · [第 42 章 检索、上下文与长期记忆](part13-agents-reasoning/chapter42/README.md) · [第 43 章 多智能体协作](part13-agents-reasoning/chapter43/README.md) · [第 45 章 智能体的评估与安全](part13-agents-reasoning/chapter45/README.md)
- **拆解了什么核心机制**：把生产级 Agent 工程里最容易出安全事故和缓存雪崩的三道护栏全部白盒化——**MCP（JSON-RPC 2.0）握手与工具发现生命周期**、**防绕过的窄接口 JSON 校验**、以及面向 Prompt Caching 的**静态前缀不可变治理 + 旧观察掩码（Observation Masking）**。
- **关键代码思路**：
  - `MockMCPServer` 强制先完成 `initialize` 才能调用 `tools/list` 和 `tools/call`；`_dispatch()` 用 `object_pairs_hook=_reject_duplicate_keys` 拦截重复 JSON 键，并用 `type(v) is not int`（而不是 `isinstance`，因为 Python 里 `isinstance(True, int)` 是 `True`！）堵住布尔伪装整数的经典漏洞，同时校验字段白名单、值域边界与工具白名单。
  - `ContextManager` 把系统提示和工具定义按 `sort_keys=True` 序列化为不可变 L1 前缀，用 SHA-256 哈希监测跨轮一致性；`render()` 完整保留最近 `keep_recent_turns` 轮观察，自动把更早的超长工具日志折叠为 `[MASKED_OBS ...]` 占位符。
- **真实运行输出与逐项解读**：

```text
[Lab 05 OK] Context Engineering & Agent Harness (Mock MCP + Narrow Interface)
  Rejected malformed/unsafe tool calls: 5/5
  Stable L1 prefix hash across turns: b66b2021956c (unchanged)
  Observation masking applied to old log (136 -> 45 chars)
  Final multi-step tool result: 317 * 28 = 8876 (trace steps=2)
```

  - `Rejected malformed/unsafe tool calls: 5/5`：重复键 `{"a":3,"a":4}`、布尔冒充整数 `{"a":true}`、越界值 `1000`、多余字段 `c`、未授权危险工具 `eval` 五类恶意/畸形载荷 100% 拦截。
  - `Stable L1 prefix hash across turns: b66b2021956c (unchanged)`：多轮调用后 L1 前缀字节流哈希完全不变，意味着线上推理引擎的 KV Prefix Cache 可以跨轮 100% 命中。
  - `Observation masking applied to old log (136 -> 45 chars)`：早期 136 字符的冗长工具返回被无破坏地压缩成 45 字符摘要占位，而最近两轮有效观察保持原文不失真。
  - `Final multi-step tool result: 317 * 28 = 8876 (trace steps=2)`：先查手册 `lookup_edition("B17") -> 317`，再算 `mul(317, 28) -> 8876`，每步参数、返回值与前缀哈希完整落盘进 `trace`。
- **推荐小实验（改参数看看）**：
  1. 把 `_dispatch` 第 82 行的 `type(v) is not int` 改成 `not isinstance(v, int)`，立刻看到 `{"a":true,"b":5}` 绕过校验算出 `1 * 5 = 5` 并导致安全断言失败！
  2. 在 `stable_prefix()` 里故意拼接一个随步数变化的字段（如 `len(self.turns)`），立刻体会「动态信息插进系统提示」如何让 L1 前缀哈希轮轮变化、Prompt Caching 彻底失效。

---

### Lab 06：纯 Python LoRA 微调与 INT8 / INT4 分组量化

- **源码**：[`labs/06_lora_and_quantization.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py)
- **对应章节**：[第 34 章 微调](part11-preference-verification/chapter34/README.md) · [第 37 章 模型压缩](part12-compression-inference/chapter37/README.md)
- **拆解了什么核心机制**：一举拆开「低门槛微调（LoRA）+ 低比特部署（INT8/INT4 量化）」两块最常用的工程积木：
  - **LoRA 支路**：$y = W_0 x + \frac{\alpha}{r} B A x$ 为什么必须初始化 $A \sim \mathcal{N}$、$B = 0$（既保证第 0 步与原模型严格等价，又不会像 $A=B=0$ 那样把梯度全卡死在零点），训练时如何做到 $W_0$ 纹丝不动只更新 $A, B$，以及上线前把 $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ 合并回主矩阵为何能做到**零额外推理延迟、数学误差低于 $10^{-12}$**。
  - **量化粒度与对称性**：面对真实大模型权重里极少数大幅值离群值（Outliers），为什么整张量（Per-Tensor）量化会被一两个极端值拖垮精度，而 **Per-Group 分组量化（如 `g=32`）** 只需每权重多花 `0.5 bit` 元数据就能把 MSE 砍掉 7–9 倍；以及在偏态分布下，**非对称量化（含零点 `zero_point`）** 为什么比对称量化省下一倍量化格子。
- **关键代码思路**：
  - `LoRALinear` 纯手写前向传播、权重无损合并 `merge_weights()`，以及 `analytic_grads()` 精确链式求导（并内置中心有限差分 `finite_diff_grads()` 逐元素交叉核对梯度公式）。
  - `quantize_symmetric()` 映射到 $[-q_{\max}, q_{\max}]$（INT8 为 $[-127,127]$、INT4 为 $[-7,7]$）；`quantize_asymmetric()` 映射到 $[0, 2^b-1]$ 并保留精确整数零点；`quantize_tensor()` 按 `group_size` 切块量化并同时报告 MSE、信噪比 SQNR（dB）和含元数据后的有效比特数。
- **真实运行输出与逐项解读**：

```text
[Lab 06 OK] Pure-Python LoRA + INT8/INT4 Per-Group Quantization
  LoRA (16->12, r=2, alpha=4): trainable=56/192 (29.2%), zero-init diff=0.00e+00, grad check=2.96e-09
  LoRA training (120 steps, W0 frozen): loss 12.5604 -> 0.0010, merge max diff=4.72e-16
  Outlier weights INT8 MSE: per-tensor=3.04e-04 vs per-group(g=32)=3.29e-05 (9.2x reduction)
  Outlier weights INT4 MSE: per-tensor=5.91e-02 (SQNR=6.5 dB) vs per-group(g=32)=8.31e-03 (SQNR=15.1 dB, 7.1x reduction, 4.50 eff bits)
  Skewed weights INT4 MSE: symmetric=1.71e-02 vs asymmetric=4.15e-03 (4.1x reduction); matvec L2 err 6.374 -> 0.823
```

  - `trainable=56/192 (29.2%)`：$12\times 16=192$ 的线性层用秩 $r=2$ 只需 $(16+12)\times 2=56$ 个可训练参数（在真实大模型 `4096x4096`、`r=16` 下这个比例低至 `0.78%`）。
  - `zero-init diff=0.00e+00, grad check=2.96e-09`：刚初始化完与原基座输出精确零偏差；走完第一步后解析梯度与中心有限差分最大误差仅 $2.96\times 10^{-9}$，手写反向传播严格正确。
  - `loss 12.5604 -> 0.0010, merge max diff=4.72e-16`：在完全冻结 `W0`（断言检验训练前后 `lora.w0 == w0_snapshot` 逐元素不变）的情况下，只更新 $A, B$ 就让目标低秩适配损失降到原值的万分之一以内；合并后与双支路前向最大误差仅 $4.72\times 10^{-16}$。
  - `INT8 9.2x reduction` / `INT4 7.1x reduction (SQNR 6.5 -> 15.1 dB, 4.50 eff bits)`：512 个权重分成 16 组（每组 32 个），仅掺入 2 个离群值（`+7.5` 和 `-6.8`）；分组量化把离群值的影响「关进」它所在的 2 个小组，其余 14 个小组重获高精度步长，仅付出 $16/32=0.5$ bit/权重的 FP16 缩放因子开销（总计 `4.50 eff bits`），就把 INT4 信噪比抬升了 `8.6 dB`，下游矩阵乘法 `Wx` 的 L2 输出误差直接从 `6.374` 暴跌到 `0.823`！
  - `Skewed weights INT4: symmetric vs asymmetric (4.1x reduction)`：对偏向正半轴的权重分布，对称量化白白浪费了几乎整个负半轴编码格，非对称量化把 MSE 砍到原来的四分之一。
- **推荐小实验（改参数看看）**：
  1. 把 `LoRALinear.__init__` 里的 `self.a` 也初始化成全零（`zeros(rank, d_in)`），立刻会触发 `assert max(...) > 1e-3` 失败——亲眼看到「对称零初始化鞍点」为何会让 LoRA 永远无法启动训练！
  2. 把离群值 `7.5` 改成 `25.0`，或者把 `group_size` 从 `32` 改成 `16` 与 `64`，观察有效比特数（存储代价）与 SQNR（精度收益）之间的量化帕累托权衡。

---

### Lab 07：Agentic RL 多轮工具 Loss Masking 与在线策略蒸馏（OPD）

- **源码**：[`labs/07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py)
- **对应章节**：[第 35 章 偏好优化与强化学习](part11-preference-verification/chapter35/README.md) · [第 36 章 蒸馏与推理](part11-preference-verification/chapter36/README.md) · [第 41 章 智能体与工具使用](part13-agents-reasoning/chapter41/README.md)
- **拆解了什么核心机制**：把 2025–2026 后训练最热的两项关键机制揉进同一个多轮工具轨迹里验证：
  1. **多轮工具交织 RL 的 Loss Masking**：在「助手思考/调用工具 → 环境返回观察 → 助手继续推理 → 输出答案」的轨迹中，环境返回的词元不是策略采样的动作，**必须打上 `mask=0`**。一旦漏掉掩码，策略梯度就会给环境词元注入虚假偏置，诱使模型去背诵/幻想「工具返回了正确答案」，而非改进自己的查询决策。
  2. **在线策略蒸馏（On-Policy Distillation, OPD / OPSD）**：在学生自己采样出的轨迹上，对每个 `mask=1` 的词元计算冻结教师与学生的对数概率差 $r_t = \log P_{\text{teacher}}(y_t \mid h_t) - \log Q_\theta(y_t \mid h_t)$ 与未来回报 $G_t = \sum_{u\ge t} r_u$（第 36.2 节式 36.4），实现**逐词元稠密信用分配**——相比终局 0/1 稀疏奖励（答错时连前面做对的步骤一起挨板子），OPD 能精准锁定出错的那一个词元，并且同样严格遵守 `mask=0` 零梯度不变性。
- **关键代码思路**：
  - `trajectory_pg_loss_and_grads()` 对一条 7 步多轮工具轨迹分别计算 `mask_tool_obs=True`（正确）与 `mask_tool_obs=False`（经典 Bug）的代理损失与解析梯度，并暴力扰动所有 `mask=0` 位置的 logits 验证损失和助手梯度完全不变。
  - `exact_two_turn_tool_mdp()` 完整枚举第 41.4.2 节的 12 条叶子路径，无需采样噪声直接对比精确梯度与未掩码虚假梯度。
  - `opd_token_signals()` 与 `AutoregressiveTreeOPD` 构建一棵「助手查询 → 随机环境观察（`mask=0`）→ 助手作答」的自回归树，既做精确逆向 KL 梯度有限差分检验，又跑完 180 步**学生在线采样（On-Policy）**的 OPD 蒸馏训练。
- **真实运行输出与逐项解读**：

```text
[Lab 07 OK] Agentic RL Tool Loss Masking + On-Policy Distillation (OPD)
  Multi-turn masking: active=4/7 assistant tokens, max |grad(mask=0)|=0.0e+00, mask-invariance diff=0.0e+00
  12-path tool MDP (Ch 41.4.2): E[R]=0.56, masked dJ/dgamma=0.00 vs unmasked spurious=+0.20
  Credit assignment (wrong rollout): Sparse RLVR=[-0.50, -0.50, mask, -0.50, -0.50] vs OPD r_t=[+0.13, +0.14, 0.00, -2.71, -1.93]
  On-Policy Distillation (180 student-sampled steps, grad check=2.62e-10): reverse-KL 2.395 -> 0.008, gold-path prob 2.4% -> 65.1% (teacher 64.8%)
```

  - `active=4/7 assistant tokens, max |grad(mask=0)|=0.0e+00, mask-invariance diff=0.0e+00`：7 步轨迹中只有 4 个助手词元计入损失，提示词与 2 条工具返回梯度精确为 `0.0`，哪怕把工具位置的 logits 乱加 `±15`，助手梯度分毫不差。
  - `E[R]=0.56, masked dJ/dgamma=0.00 vs unmasked spurious=+0.20`：与第 41.4.2 节手算结果分毫不差！代表环境观察的参数 $\gamma$ 真实导数必为 `0.00`，忘记掩码立刻凭空多出 `+0.20` 的虚假梯度。
  - `Sparse RLVR=[-0.50, -0.50, mask, -0.50, -0.50] vs OPD r_t=[+0.13, +0.14, 0.00, -2.71, -1.93]`：这一行最能看懂 OPD 的威力——一条前两步推理正确、第 4 步算错的轨迹，稀疏 RLVR 只能对全部助手词元一刀切罚 `-0.50`；而 OPD 给了前两步正确步骤正反馈（`+0.13, +0.14`）、工具观察严格 `0.00`，并把 `-2.71` 的重锤精准砸在出错那一步上！
  - `reverse-KL 2.395 -> 0.008, gold-path prob 2.4% -> 65.1% (teacher 64.8%)`：只靠学生自己采样轨迹 + 教师逆向 KL 评分训练 180 步，掩码逆向 KL 暴降 99.7%，学生生成最优路径的概率从 `2.4%` 一路追平教师上限（约 `64.8%`，因为环境自身命中率上限是 `85%`），且工具位置参数全程零更新。
- **推荐小实验（改参数看看）**：
  1. 在 `AutoregressiveTreeOPD.exact_opd_gradient()` 里把 `g0_ret`（完整未来回报 $r_0 + r_2$）改成只用即时信号 `r_0`（漏掉后半句，对应第 36.2.3 节），立刻会看到 `OPD reverse-KL gradient check failed`，直观理解为什么序列级逆向 KL 必须累加未来回报 $G_t$！
  2. 把 `trajectory_pg_loss_and_grads` 中工具观察的 `mask_tool_obs` 设为 `False`，打印工具词元收到的非零梯度并观察掩码不变性断言如何报错。

---

### Lab 08：2D 具身控制与动作分块（ACT / VLA 时序集成仿真）

- **源码**：[`labs/08_embodied_vla_control_loop.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/08_embodied_vla_control_loop.py)
- **对应章节**：[第 76 章 世界模型（一）](part19-world-models-embodied/chapter76/README.md) · [第 77 章 世界模型（二）](part19-world-models-embodied/chapter77/README.md) · [第 78 章 世界模型（三）](part19-world-models-embodied/chapter78/README.md) · [第 79 章 具身智能与视觉语言动作模型](part19-world-models-embodied/chapter79/README.md)
- **拆解了什么核心机制**：把第 79 章贯穿全章的「**把蓝色积木移到托盘里**」搬进零依赖的 2D 物理桌面，完整还原真实机器人 VLA 部署时最致命的三大 Sim2Real 干扰——**相机与模型推理延迟（`obs_delay=2` 步）、观测高斯噪声（`0.42 cm`）、执行器噪声与运输中途托盘被人碰移（`tray_shift=(+4.2, +2.2) cm`）**——并在完全相同的运动技能规划器下，公平对比三种控制架构：
  1. **开环单次规划（`open_loop`）**：只看初始帧一口气算完全程并盲目执行；
  2. **朴素闭环单步反应控制（`reactive_step`）**：每步直接拿延迟且带噪的画面算下一步位移；
  3. **延迟补偿动作分块 + ACT 时序集成（`chunking_ensemble`）**：结合第 76.5 节「先验预测 + 后验校正」的思想，先沿最近执行动作队列前向推演消除延迟相位滞后，再每步预测 $H=8$ 步动作块，最后用指数衰减权重 $w(\text{age}) \propto \exp(-m \cdot \text{age})$ 将覆盖当前时刻的多块预测平滑融合。
- **关键代码思路**：
  - `forward_compensate_gripper()` 从延迟观测 $s_{t-d}$ 出发，累加最近 $d$ 步已执行的动作队列来补偿相机+推理延迟（在零噪声下精确还原真值，误差 `< 1e-12`）。
  - `temporal_ensemble_weights()` 实现 ACT 风格的指数时序加权融合，既平滑掉单帧视觉抖动（大幅降低控制加加速度 `jerk`），又让新近块占更高权重从而快速响应托盘位移。
  - `self_test()` 先在无延迟、无噪声、托盘静止的理想世界验证**三种控制器均为 100% 成功**（排除规划器本身偏袒），再切到带延迟+噪声+托盘移位的 40 轮多种子评测，用硬断言验证架构差距。
- **真实运行输出与逐项解读**：

```text
[Lab 08 OK] 2D Embodied Control & Action Chunking (ACT/VLA Temporal Ensembling)
  Invariants: ensemble weight sum=1.000000000000, zero-noise latency compensation err=0.00e+00, ideal-world success=100%
  Disturbed 40-ep eval (delay=2, noise=0.42cm, tray_shift=(4.2, 2.2)cm):
    Open-Loop Single-Shot     -> success= 0.0%, final_err=5.70cm, track_err=7.75cm, jerk=0.06
    Closed-Loop Reactive      -> success= 5.0%, final_err=2.11cm, track_err=7.05cm, jerk=0.24
    Chunking + Temp Ensemble  -> success=100.0%, final_err=0.56cm, track_err=3.38cm, jerk=0.07
```

  - `ideal-world success=100%`：没有延迟和扰动时，连开环都能 100% 把积木放进托盘——说明后续分化 100% 源自延迟、噪声与中途扰动。
  - `Open-Loop Single-Shot -> success=0.0%, final_err=5.70cm, jerk=0.06`：轨迹看着极稳（`jerk=0.06`），但全程闭眼飞向旧托盘，中途托盘挪走后把积木稳稳丢在 5.70 cm 外的空地上，成功率归零。
  - `Closed-Loop Reactive -> success=5.0%, final_err=2.11cm, track_err=7.05cm, jerk=0.24`：看见托盘移位后确实追过去了（终点误差从 `5.70cm` 缩到 `2.11cm`），但因为直接用 2 步前的旧画面叠加相机噪声做反应，产生严重延迟超调和来回抖动（`jerk=0.24`，是动作分块的 3.4 倍），常常松爪时已冲过托盘半径（`1.50cm`），成功率只有 `5.0%`。
  - `Chunking + Temp Ensemble -> success=100.0%, final_err=0.56cm, track_err=3.38cm, jerk=0.07`：前向状态补偿消除 2 步延迟滞后，ACT 时序集成滤掉观测高频抖动，遇到托盘大幅移位时实时重规划平滑拐弯，40 轮全部精准落盘（`final_err=0.56cm`，连开环水平的平滑度 `jerk=0.07` 也保住了）！
- **推荐小实验（改参数看看）**：
  1. 把 `SimConfig` 里的 `obs_delay` 调成 `0` 但保留 `sensor_noise=0.42` 与 `tray_shift`，对比 `reactive_step` 与 `chunking_ensemble` 的 `jerk` 和成功率，单独拆出「时序集成降噪」的贡献。
  2. 把 `ensemble_decay` 从 `0.45` 调到 `0.0`（完全等权平均旧块与新块）或 `5.0`（几乎只信最新一块、退化为无时序集成），观察平滑度（`jerk`）与扰动响应速度（`track_err` / `final_err`）之间经典的工程权衡。

---

## 6. 下一步往哪里走？

- **按方向串联理论与实验**：查阅 [学习路线导览](learning-paths.md) 或 [完整目录](contents.md)，把每个实验嵌入对应篇章的学习节奏中。
- **深入前沿工程架构**：阅读 [前沿工程专题](frontier-engineering.md)，衔接 vLLM / SGLang、上下文工程、MCP/A2A/Skills、Agentic RL/OPD、生产级全栈 RAG 与具身 VLA 工具链。
- **配置 GPU 与开源生态**：参考 [快速上手、环境准备与符号速查](getting-started.md)，按你的硬件档位从零 GPU 过渡到 Apple Silicon、单卡 24 GB 或云端集群实验。
