# 专题四：现代推理引擎架构与低门槛微调部署

> **定位与边界**：本专题衔接本书第 32–34 章与第 37–39 章的底层机制，面向 2025–2026 主流开源推理与训练工程栈，系统拆解 Prefill/Decode 物理瓶颈、分页与基数树 KV 缓存、连续批处理与 PD 分离、低比特量化粒度权衡，以及微调/部署选型与显存账本。文中所有具体数值均由公开模型结构参数代入解析公式算得，**不虚构任何 GPU 实测吞吐曲线或榜单分数**。
>
> - **对应教材章节**：[第 32 章 训练与推理硬件](../part10-hardware-parallel/chapter32/README.md) · [第 33 章 超越单节点的并行](../part10-hardware-parallel/chapter33/README.md) · [第 34 章 微调](../part11-preference-verification/chapter34/README.md) · [第 37 章 模型压缩](../part12-compression-inference/chapter37/README.md) · [第 38 章 高效推理](../part12-compression-inference/chapter38/README.md) · [第 39 章 推理服务系统](../part12-compression-inference/chapter39/README.md)
> - **配套白盒子实验**（详见 [白盒子实战实验指南](../labs-guide.md)）：[`Lab 01`（字节级 BPE 与增量 GQA KV 缓存）](https://github.com/SIITW/d2l-extended/blob/main/labs/01_mini_bpe_and_attention.py) · [`Lab 03`（RadixAttention 前缀树与分页 KV 调度）](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py) · [`Lab 06`（LoRA 低秩适应与分组量化）](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py)

---

## 1. Roofline 视角下的 Prefill 与 Decode 物理模型

同一套解码器权重、同一块 GPU，为什么读取 4,000 个提示词元（Prefill，预填充）只需几百毫秒，而逐个生成 4,000 个输出词元（Decode，解码）却要耗费数十秒？理解现代推理引擎的一切设计，必须从[第 14 章](../part04-training-performance/chapter14/README.md)与[第 32 章](../part10-hardware-parallel/chapter32/README.md)引入的 **Roofline（屋顶线）性能模型**出发。

### 1.1 计算强度与硬件屋脊点

设加速器在目标精度下的峰值矩阵算力为 $\Pi_{\mathrm{peak}}$（单位：$\mathrm{FLOP/s}$），高带宽显存（HBM）的峰值有效带宽为 $\beta_{\mathrm{mem}}$（单位：$\mathrm{Byte/s}$）。对于任意算子或推理阶段，记其完成的计算量为 $F$（$\mathrm{FLOPs}$）、与 HBM 交换的字节数为 $Q$（$\mathrm{Bytes}$），则**计算强度**（Arithmetic Intensity）与硬件**屋脊点**（Ridge Point）定义为：

$$
I = \frac{F}{Q}, \qquad I^* = \frac{\Pi_{\mathrm{peak}}}{\beta_{\mathrm{mem}}}, \qquad \Pi_{\mathrm{attainable}}(I) = \min\!\left(\Pi_{\mathrm{peak}},\; I \cdot \beta_{\mathrm{mem}}\right).
$$

- 当 $I < I^*$ 时，算子处于**访存带宽受限区**（Memory-Bandwidth-Bound）：芯片绝大部分时间在等待字节从 HBM 搬运到片上缓存（SRAM），单纯提高算力无济于事。
- 当 $I \ge I^*$ 时，算子处于**计算受限区**（Compute-Bound）：张量核心（Tensor Core）被充分喂饱，性能逼近峰值算力 $\Pi_{\mathrm{peak}}$。

现代数据中心 GPU 在 BF16 / FP8 精度下的屋脊点 $I^*$ 通常在数百 $\mathrm{FLOP/Byte}$ 量级（FP8 相比 BF16 峰值算力翻倍而显存带宽不变，因此 $I^*$ 进一步翻倍，意味着达到计算受限需要更大的有效批量）。

### 1.2 线性投影层的 Prefill 与 Decode 对比

考察解码器中占主导地位的线性投影 $Y = X W^\top$，其中激活 $X \in \mathbb{R}^{B_{\mathrm{tok}} \times d_{\mathrm{in}}}$，权重 $W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$，权重量化位宽为 $b_w$ 字节/参数，激活为 $b_a$ 字节/元素。一次前向中，一次乘加计 $2$ 次浮点运算：

$$
F_{\mathrm{linear}} = 2 B_{\mathrm{tok}} d_{\mathrm{in}} d_{\mathrm{out}}, \qquad
Q_{\mathrm{linear}} \approx b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a B_{\mathrm{tok}}(d_{\mathrm{in}} + d_{\mathrm{out}}).
$$

在典型解码器隐藏维度 $d_{\mathrm{in}}, d_{\mathrm{out}} \ge 2048$ 下，只要 $B_{\mathrm{tok}} \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$，流量就由权重读取 $b_w d_{\mathrm{in}} d_{\mathrm{out}}$ 主导，计算强度退化为简洁的解析近似：

$$
I_{\mathrm{linear}} \approx \frac{2 B_{\mathrm{tok}}}{b_w}.
$$

这一公式直接揭示了推理两阶段的本质分化：

1. **Prefill（预填充）阶段——计算受限**：即使只有单条长提示（例如 $P = 2048$ 个词元），有效词元批量 $B_{\mathrm{tok}} = P$ 也远大于硬件屋脊点需求（BF16 下 $b_w = 2$，仅需数百个词元即可跨过屋脊点）。一次读取权重被数千个位置复用，张量核心接近饱和。Prefill 直接决定**首词元延迟（TTFT, Time to First Token）**。
2. **Decode（解码）阶段——访存带宽受限**：自回归生成每步对每条请求只推进 $1$ 个新词元。当并发请求数 $B_{\mathrm{req}} = 1$ 时，$B_{\mathrm{tok}} = 1$，BF16 下 $I_{\mathrm{linear}} \approx 1\;\mathrm{FLOP/Byte} \ll I^*$，GPU 算力利用率不足百分之一！即使并发提升到 $B_{\mathrm{req}} = 32$，在 BF16 下 $I_{\mathrm{linear}} \approx 32\;\mathrm{FLOP/Byte}$，仍远低于数据中心 GPU 的屋脊点。Decode 直接决定**单输出词元延迟（TPOT, Time Per Output Token）**或**词元间隔延迟（ITL, Inter-Token Latency）**。

### 1.3 KV Cache 精确显存公式与访存拐点

Decode 阶段不仅要每步把整份模型权重从 HBM 重读一遍，还要把此前所有历史位置的键（Key）和值（Value）张量从 HBM 读入片上计算注意力。设解码器共有 $L$ 层，每层采用分组查询注意力（GQA，详见[第 11 章](../part03-sequences-attention/chapter11/README.md)与[第 38 章](../part12-compression-inference/chapter38/README.md)），键值头数为 $H_{\mathrm{kv}}$，单头维度为 $d_h$，单条序列当前总长度（提示加已生成）为 $S$，KV 缓存元素占 $b_{\mathrm{kv}}$ 字节（BF16/FP16 为 $2$，FP8/INT8 为 $1$，INT4 为 $0.5$），则**单条序列的精确 KV Cache 显存占用**为：

$$
M_{\mathrm{KV}}(S) = 2 \cdot L \cdot H_{\mathrm{kv}} \cdot d_h \cdot S \cdot b_{\mathrm{kv}}.
$$

其中系数 $2$ 对应 Key 与 Value 两份张量。当并发服务 $B$ 条平均长度为 $S$ 的序列时，总 KV Cache 占用为 $B \cdot M_{\mathrm{KV}}(S)$。

> **解析算例（按结构公式计算，非实测数据）**：考虑一个典型的 8B 级 GQA 解码器配置（$L = 32,\; H_q = 32,\; H_{\mathrm{kv}} = 8,\; d_h = 128$）：
>
> - BF16 KV（$b_{\mathrm{kv}} = 2$）：单词元 KV 占用 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\;\mathrm{Bytes} = 128\;\mathrm{KiB/token}$。
> - 当单条上下文长度达到 $S = 32{,}768$ 时，仅单条请求的 KV Cache 就占 $32{,}768 \times 128\;\mathrm{KiB} = 4.0\;\mathrm{GiB}$；若同时服务 $B = 16$ 条同样长度的请求，KV Cache 需 $64.0\;\mathrm{GiB}$，是 8B 模型 BF16 权重（约 $16\;\mathrm{GB}$）的 **4 倍以上**。
> - 若改用 FP8 KV（$b_{\mathrm{kv}} = 1$），同等容量下最大并发批量或最大上下文直接翻倍。

同时，Decode 每步在注意力层读取 KV Cache 的总流量为 $B \cdot M_{\mathrm{KV}}(S)$，而读取模型权重的流量固定为 $M_{\mathrm{weight}} = b_w P$。当满足

$$
B \cdot M_{\mathrm{KV}}(S) > M_{\mathrm{weight}} \iff B \cdot S > \frac{b_w P}{2 L H_{\mathrm{kv}} d_h b_{\mathrm{kv}}}
$$

时，**解码瓶颈从「权重带宽受限」进一步转移为「KV 缓存带宽受限」**。此时单纯增大并发 $B$ 不再摊薄每词元访存，反而线性拉长 ITL。这也是压缩 $H_{\mathrm{kv}}$（GQA/MQA）、压缩潜空间维度（如 DeepSeek 系列的多头潜在注意力 MLA，见[第 40 章](../part12-compression-inference/chapter40/README.md)）和量化 KV Cache 在长上下文高并发下收益巨大的根本原因。

| 推理服务指标 | 定义 | 主导物理瓶颈 | 关键优化杠杆 |
|---|---|---|---|
| **TTFT**（首词元延迟） | 从收到请求到发出第 1 个输出词元的时间 | Prefill 计算量 + 排队延迟 | 前缀复用（Radix/APC）、FP8 矩阵核、Chunked Prefill、PD 分离 |
| **TPOT / ITL**（词元间隔） | 相邻两个输出词元之间的平均/分位耗时 | 权重 + KV Cache 的 HBM 带宽 | 权重量化（W4A16/FP8）、GQA/MLA、推测解码、控制并发与块预填充 |
| **吞吐量（Tokens/s）** | 单位时间全系统生成的有效词元总数 | 显存容量（决定最大并发 $B$）与算力 | PagedAttention 消碎片、Continuous Batching、FP8 KV、大批量解码 |
| **Goodput（有效吞吐）** | **同时满足 TTFT 与 TPOT SLO** 的请求吞吐率 | Prefill/Decode 耦合干扰与尾延迟 | Chunked Prefill 预算上限、PD 分离独立扩缩容、前缀感知路由 |

---

## 2. KV Cache 显存虚拟化与前缀复用：PagedAttention 与 RadixAttention

由上节可知，推理服务的并发上限直接受限于 GPU 显存中能装下多少条请求的 KV Cache。然而早期推理框架为每条请求按 `max_seq_len` 一次性分配连续显存，导致大量显存陷入三类浪费：**预留碎片**（请求实际只生成 200 词元却预占 4096 槽位）、**内部碎片**与**外部碎片**（长短请求交替释放造成不连续空洞）。现代推理引擎通过**分页虚拟化**与**前缀树复用**两层机制彻底改写了 KV 内存管理。

### 2.1 PagedAttention：页表映射与写时复制（vLLM）

vLLM 提出的 **PagedAttention**（原理见[第 39.3 节](../part12-compression-inference/chapter39/39-03.md)）直接借鉴操作系统的虚拟内存分页思想：

1. **物理块池（Physical Block Pool）**：启动时将扣除模型权重与激活余量后的全部可用显存预先划分为固定大小的物理块，每块容纳 $B_p$ 个词元的 KV（典型值 $B_p = 16$ 或 $32$）。
2. **逻辑块与块表（Block Table）**：每条请求的序列按逻辑顺序划分为 $0, 1, 2, \dots$ 号逻辑块，主机端维护一张轻量级块表 `block_table[req_id][logical_idx] -> physical_block_id`，物理块在显存中无需连续存放，按需动态分配。
3. **有界内部碎片**：每条序列只有最后一个未填满的块存在空槽，内部碎片严格不超过 $(B_p - 1)$ 个词元，显存利用率显著提升。
4. **引用计数与写时复制（Copy-on-Write, CoW）**：在共享系统提示、Parallel Sampling（`n > 1`）或 Beam Search 场景中，多条派生序列的块表指向相同的物理前缀块，物理块的引用计数 `ref_count` 递增。当某条分支需要向最后一个**未满且 `ref_count > 1` 的共享块**追加新词元时，分配器申请一个新的物理块，将原块中已有槽位复制过去，递减原块 `ref_count`，再在新块上写入当前词元的 KV，避免破坏兄弟分支的历史状态。

下面是一段极简、自包含的纯 Python 片段，演示 PagedAttention 块表与 CoW 分叉的精确状态转移：

```python
from dataclasses import dataclass, field


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    tokens: list[int] = field(default_factory=list)


class PagedKVManager:
    """Minimal PagedAttention block table with Copy-on-Write (CoW)."""

    def __init__(self, num_blocks: int, block_size: int = 4) -> None:
        self.block_size = block_size
        self.pool = [PhysicalBlock(i) for i in range(num_blocks)]
        self.free_ids = list(range(num_blocks))
        self.tables: dict[str, list[int]] = {}

    def _alloc(self) -> int:
        if not self.free_ids:
            raise MemoryError("KV physical block pool exhausted")
        bid = self.free_ids.pop()
        self.pool[bid].ref_count = 1
        self.pool[bid].tokens.clear()
        return bid

    def fork(self, src_req: str, dst_req: str) -> None:
        """Zero-copy fork: share all physical blocks and increment ref_count."""
        self.tables[dst_req] = list(self.tables[src_req])
        for bid in self.tables[dst_req]:
            self.pool[bid].ref_count += 1

    def append_token(self, req: str, token_id: int) -> bool:
        """Append one token; returns True if Copy-on-Write occurred."""
        table = self.tables.setdefault(req, [])
        cow_triggered = False
        if not table or len(self.pool[table[-1]].tokens) == self.block_size:
            table.append(self._alloc())
        else:
            last_id = table[-1]
            if self.pool[last_id].ref_count > 1:
                # Copy-on-Write before mutating a shared partial block
                new_id = self._alloc()
                self.pool[new_id].tokens = list(self.pool[last_id].tokens)
                self.pool[last_id].ref_count -= 1
                table[-1] = new_id
                cow_triggered = True
        self.pool[table[-1]].tokens.append(token_id)
        return cow_triggered
```

### 2.2 RadixAttention：基数树、引用计数与叶节点 LRU 驱逐（SGLang）

在多轮对话、智能体工具循环、Few-shot 提示以及 Tree-of-Thoughts 分支推理中，不同请求在**时间上并不同步**，却共享大量公共前缀。如果请求结束后就立刻释放其 KV 块，后续轮次不得不重新做一次昂贵的 Prefill。

SGLang 引入的 **RadixAttention**（衔接[第 39.4 节](../part12-compression-inference/chapter39/39-04.md)）不再把已完成的 KV 块直接回收，而是将所有缓存的 KV 块组织成一棵**基数树（Radix Tree，即压缩前缀树）**：

- **节点与边结构**：每条边由一段词元子序列（按块粒度或词元粒度）标记，对应显存中存放该段 KV 的物理块索引；每个节点记录两个关键元数据——`ref_count`（当前正在使用该前缀路径的在途请求数）与 `last_access`（最近一次命中访问的逻辑时间戳）。
- **最长前缀匹配与加锁（`match_prefix`）**：新请求到达时，从根节点沿词元序列向下匹配，遇到部分重合边时执行**边分裂（Edge Split）**；将命中的整条根到节点路径上所有节点 `ref_count += 1`（锁定，防止计算期间被驱逐）并刷新 `last_access`。
- **增量写入与解锁（`insert` / `release`）**：请求完成 Prefill/Decode 后，将新算出的后缀 KV 块挂接到树中，并在请求结束时将路径上 `ref_count -= 1`。此时 KV 块仍留在显存中供未来请求复用。
- **引用计数保护下的叶节点 LRU 驱逐**：当物理块池不足以分配新块时，驱逐器**仅从 `ref_count == 0` 的叶节点中选取 `last_access` 最小的节点**释放其物理块并从父节点摘除；若父节点因失去所有子节点而变成新的未锁定叶节点，则可继续进入下一轮驱逐。这种**自底向上的叶节点 LRU 顺序**天然保证了被多个分支共享的高价值公共祖先（如系统提示、工具 JSON Schema）最后才被淘汰。

> **动手验证**：运行本仓库零 GPU 白盒子实验 [`labs/03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py)，可在本地 CPU 上完整观察多轮请求进入 Radix Tree 时，共享前缀命中率如何上升、`ref_count` 如何锁定在途路径，以及显存压力触发叶节点 LRU 驱逐后公共前缀如何被保留。

| 机制维度 | 传统连续分配 | PagedAttention + APC（vLLM） | RadixAttention（SGLang） |
|---|---|---|---|
| **KV 存储结构** | 请求独占连续张量 | 固定大小物理块 + 每请求块表 | 物理块池 + 全局基数树索引 |
| **碎片率** | 极高（预留 + 外部碎片） | 仅末块存在 $\le B_p-1$ 槽内部碎片 | 与分页池一致，仅末块存在有界碎片 |
| **前缀复用粒度** | 不支持或仅限手工固定系统前缀 | 块哈希精确匹配（自动前缀缓存 APC） | 树状任意长度最长前缀匹配 + 边分裂 |
| **驱逐与调度协同** | 请求结束即全量释放 | 基于块哈希的 LRU 淘汰 | 拓扑自底向上叶节点 LRU + **前缀感知批调度（LPM）** |
| **典型受益场景** | 单轮离线定长批处理 | 高并发异长请求、并行采样、多租户 | 多轮对话、Agent 工具轨迹、树搜索、结构化提示模板 |

---

## 3. 调度器演进：Continuous Batching、Chunked Prefill 与 PD 分离

解决了显存怎么放，下一个核心问题就是**每个 GPU 迭代步该算哪些请求的哪些词元**。

### 3.1 Continuous Batching 与 Chunked Prefill

1. **Static Batching 的气泡浪费**：将 $B$ 条请求打包一起生成，必须等到全批最长那条输出 `EOS` 才能整体释放，短请求结束后留下的槽位持续空转。
2. **Continuous Batching（迭代级连续批处理）**：调度器以**单次前向步（Iteration）**为单位动态组装批次：任何请求一旦输出停止符立即退出并释放锁定，等待队列中的新请求立刻补位。
3. **Prefill–Decode 干扰与 Chunked Prefill（分块预填充）**：在共置引擎中，如果一条 16k 词元的长提示一次性进入迭代步，该步耗时会从几十毫秒暴涨至数百毫秒，所有正在解码的并发请求都被迫冻结等待，造成严重的 TPOT 尾延迟毛刺。
   - **Chunked Prefill**（Sarathi-Serve / vLLM / SGLang，详见[第 39.2 节](../part12-compression-inference/chapter39/39-02.md)）为每次迭代步设定一个**词元总预算** $T_{\mathrm{budget}}$（例如 $512 \sim 2048$）。
   - 调度器优先为所有运行中的解码请求各分配 $1$ 个词元（共 $B_{\mathrm{dec}}$ 个），再把剩余预算 $T_{\mathrm{budget}} - B_{\mathrm{dec}}$ 切给等待中的 Prefill 请求，将其长提示拆成多个片段与解码词元**合并进入同一次前向 GEMM**。
   - **Roofline 协同效应**：原本处于访存受限区的 Decode 线性层，因为搭便车拼入了数百个 Prefill 词元，权重读取被复用，有效计算强度直接推向屋脊点附近，同时每步耗时被 $T_{\mathrm{budget}}$ 严格封顶。
   - **不可忽视的代价**：将长度为 $P$ 的提示切成 $c$ 块依次预填充时，第 $j$ 块在计算注意力时必须重新读取前 $j-1$ 块已写入 HBM 的 KV 缓存，总 KV 读取量按等差数列增长（约为整块预填充的 $\frac{c+1}{2}$ 倍）。因此 $T_{\mathrm{budget}}$ 过小会增加冗余 KV 访存，过大又会放宽 ITL 抖动上界，需在两者的帕累托前沿上取舍。

### 3.2 Prefill–Decode（PD）分离架构

即便启用了 Chunked Prefill，Prefill 与 Decode 在同一组 GPU 上共置仍存在结构性矛盾：

- **最优并行拓扑不同**：Prefill 是计算受限的长序列处理，往往偏好适度的张量并行（TP）或上下文并行（CP）以压低 TTFT；Decode 是带宽与容量受限的高并发处理，在 MoE 模型下更偏好大批量数据并行（DP）配合专家并行（EP）以摊薄每个专家的权重访存。
- **SLO 相互传染**：突发长提示流量仍会通过共享队列与显存池冲击在线流式对话的 TPOT 稳定性。

因此，大规模高并发服务逐步演进为 **Prefill–Decode（PD）分离架构**（DistServe / Splitwise / Mooncake / SGLang PD / vLLM Disaggregated，原理见[第 39.8 节](../part12-compression-inference/chapter39/39-08.md)）：

```mermaid
flowchart LR
    C["客户端请求流"] --> R["前缀感知路由器与全局 KV 元数据面"]
    R -->|"路由至高前缀命中或低负载实例"| P["Prefill 实例池：计算优化型 GPU"]
    P -->|"1. 预填充提示并采样首词元 y1"| C
    P -->|"2. 逐层异步推送增量 KV 块"| X["高速 KV 传输平面：NVLink / RDMA / NIXL"]
    X -->|"3. 写入预留物理块并确认就绪"| D["Decode 实例池：高带宽大容量 GPU"]
    R -->|"同步请求句柄与页表元数据"| D
    D -->|"4. 连续批处理自回归解码 y2..ym"| C
    D -.->|"冷前缀 KV 卸载与跨机复用"| S["分级 KV 缓存池：主机 DRAM / NVMe"]
    S -.->|"按需拉取历史前缀块"| P
```

### 3.3 PD 分离中的 KV 传输权衡与流水线重叠条件

PD 分离用**跨实例 KV 传输开销**换取**计算与显存资源的彻底解耦**。设单条需传输的提示净长（扣除 Decode 侧已命中前缀后）为 $S_{\mathrm{xfer}}$，需要跨节点发送的字节数为 $M_{\mathrm{KV}}(S_{\mathrm{xfer}}) = 2 L H_{\mathrm{kv}} d_h S_{\mathrm{xfer}} b_{\mathrm{kv}}$。在有效单向网络带宽 $\beta_{\mathrm{net}}$ 与握手延迟 $t_{\mathrm{lat}}$ 下，串行传输时间为：

$$
t_{\mathrm{xfer}} = \frac{M_{\mathrm{KV}}(S_{\mathrm{xfer}})}{\beta_{\mathrm{net}}} + t_{\mathrm{lat}}.
$$

若采用[第 39.8.2 节](../part12-compression-inference/chapter39/39-08.md)推导的**逐层流水线交接**（第 $i$ 层预填充耗时 $c_i$，传输耗时 $x_i$），第 $i$ 层算完立刻经独立 RDMA/NVLink 流推送，同时计算第 $i+1$ 层：

- 当满足 **计算覆盖传输条件** $x_i \le c_i$ 时，前 $L-1$ 层的传输被后续层计算隐藏，总交接额外暴露延迟仅为最后一层 $x_L$；
- 当满足 **带宽瓶颈条件** $x_i > c_i$（例如在无 RDMA 的普通千兆/万兆以太网上跑高 $H_{\mathrm{kv}}$ 的 BF16 模型）时，传输队列逐层堆积，暴露等待达 $(L-1)(x - c) + x$，反而把 TTFT 与首段 ITL 拖垮。

**工程判据**：

- **何时引入 PD 分离**：存在明显长短提示混合、对 TTFT 与 TPOT 有严格双 SLO 约束、具备 NVLink / InfiniBand / RoCE RDMA 高速互联（结合 NIXL 或类似点对点引擎），且模型采用了 GQA/MLA 或 FP8 KV（显著压缩 $M_{\mathrm{KV}}$）的中大型集群。
- **何时坚持共置 + Chunked Prefill**：单节点或中小规模集群、跨节点仅有低速以太网、提示普遍较短（例如 $< 512$ 词元）或工作负载高度均匀时，共置方案运维复杂度低得多且免去 KV 跨机搬运。

---

## 4. 低比特量化权衡：从 BF16 / FP8 到 INT4 / NVFP4 与分组粒度

在 Roofline 模型中，量化扮演着两重截然不同的角色：

1. **仅权重量化（Weight-Only，如 `W4A16` / `W8A16`）**：权重在 HBM 中以 4-bit 或 8-bit 紧凑存放，读取到寄存器后即时反量化为 FP16/BF16 与激活做矩阵乘。它不增加峰值算力，但把访存字节 $b_w$ 压缩至原来的 $1/4 \sim 1/2$，**直接加速访存受限的 Decode 阶段并大幅压低显存门槛**。
2. **权重 + 激活联合量化（`W8A8` FP8/INT8、`W4A4` NVFP4/MXFP4）**：同时量化权重与激活，调用硬件原生低比特 Tensor Core 指令，**同时加速计算受限的 Prefill 与大批量 Decode**；但激活往往包含幅度比均值高出数十倍的通道级离群值（Outliers，详见[第 37.2 节](../part12-compression-inference/chapter37/37-02.md)），数值难度远高于仅权重量化。
3. **KV Cache 量化（`FP8 KV` / `INT8 KV` / `INT4 KV`）**：压缩持久历史状态 $b_{\mathrm{kv}}$，直接扩大长上下文最大并发 $B$ 并缓解长序列解码的 KV 带宽瓶颈（见[第 38.6 节](../part12-compression-inference/chapter38/38-06.md)）。

### 4.1 对称/非对称量化与分组有效位宽公式

对一组实数张量元素 $x$ 实施 $b$ 比特均匀量化：

- **对称量化（Symmetric）**：零点固定为 $0$，量化范围 $[-q_{\max}, q_{\max}]$（$q_{\max} = 2^{b-1}-1$），缩放因子与反量化为

$$
s = \frac{\max |x|}{q_{\max}}, \qquad q = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right),\; -q_{\max},\; q_{\max}\right), \qquad \hat{x} = s \cdot q.
$$

- **非对称量化（Asymmetric）**：引入整数零点 $z$ 对齐不对称分布 $[x_{\min}, x_{\max}]$，充分利用全部 $2^b$ 个格点：

$$
s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \qquad z = \mathrm{round}\!\left(-\frac{x_{\min}}{s}\right), \qquad \hat{x} = s \cdot (q - z).
$$

若整张权重矩阵共用唯一一个缩放因子 $s$（**Per-Tensor 逐张量量化**），只要矩阵中出现极少数大离群值，步长 $s$ 就会被急剧撑大，导致绝大多数正常权重全部被舍入成 $0$ 或相邻一两个格点，重构误差剧增。解决办法是缩小共享缩放因子的粒度：从**逐通道（Per-Channel / Per-Token）**进一步细化到**分组量化（Per-Group / Microscaling）**，即每连续 $g$ 个元素独享一个缩放因子（$b_s$ 比特）与可选零点（$b_z$ 比特）。由此可得每参数的**有效位宽**：

$$
b_{\mathrm{eff}} = b + \frac{b_s + b_z}{g}.
$$

> **解析对比（公式直接算得）**：
> - `INT4` 分组对称量化（$b=4,\; g=128,\; b_s=16\;\text{bits FP16},\; b_z=0$）：$b_{\mathrm{eff}} = 4 + 16/128 = 4.125\;\mathrm{bits/param}$，仅增加约 3.1% 元数据开销即可把离群值隔离在单组 $128$ 个元素内。
> - `NVFP4` 微块缩放格式（$b=4,\; g=16,\; b_s=8\;\text{bits FP8 E4M3}$，叠加逐张量 FP32 二级缩放）：$b_{\mathrm{eff}} \approx 4 + 8/16 = 4.5\;\mathrm{bits/param}$，在极小微块 $g=16$ 上同时兼顾硬件指令吞吐与 4-bit 浮点非均匀动态范围。

> **动手验证**：运行 [`labs/06_lora_and_quantization.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/06_lora_and_quantization.py)，可在零 GPU 环境下直接对比含离群值权重在 Per-Tensor 与 Per-Group 对称/非对称量化下的均方误差（MSE）悬殊差异。

### 4.2 主流数值格式与量化方案对比矩阵

| 格式 / 方案 | 典型表示 | 典型缩放粒度 | 主缓解瓶颈 | 硬件原生加速要求 | 核心优势与风险边界 |
|---|---|---|---|---|---|
| **BF16** | `1e8m7`（16-bit） | 无需量化缩放 | 精度基准线 | Ampere 及以上主流 GPU | 动态范围与 FP32 一致，几乎无溢出风险；显存与带宽成本最高 |
| **FP8（E4M3 / E5M2）** | `W8A8`（8-bit 浮点） | 逐张量 / 逐通道 / 块级 `128x128` | Prefill 算力 + Decode 带宽与显存 | Hopper / Blackwell / 新一代加速器原生 FP8 Tensor Core | 相对 BF16 几乎无感掉点，在线推理生产主力；老卡（如 Ampere）仅能做反量化 `W8A16` |
| **INT8（`W8A8`）** | 8-bit 整数 | 权重逐通道 + 激活逐词元（常配 SmoothQuant） | 算力与带宽 | Turing / Ampere / Hopper 等广泛支持 | 硬件覆盖面广；遇到强激活离群值时需做等价缩放或旋转（第 37.2、37.4 节） |
| **INT4（`W4A16`）** | AWQ / GPTQ / GGUF | 分组 $g \in \{32, 64, 128\}$ | 单机/低并发 Decode 带宽与显存容量 | 通用 GPU/CPU（解包反量化核函数） | 显存压至 BF16 约 $1/4$，消费级显卡运行大模型的首选；大批量计算受限时反量化开销显现 |
| **NVFP4 / MXFP4（`W4A4`）** | `1e2m1`（4-bit 浮点）+ 微块缩放 | 微块 $g = 16$（NVFP4, E4M3 scale）或 $g = 32$（MXFP4, E8M0 scale） | 算力、带宽与显存同步压缩 | Blackwell 等支持原生 FP4 Tensor Core 架构 | 比 INT4 更好地匹配正态分布尾部，兼具 `W4A4` 极高算力上限；对敏感层（如输出头、MoE 路由、首尾层）通常需回退高精度或配合 QAT/校准 |

---

## 5. 低门槛微调、分布式训练与推理部署全景选型与显存账本

### 5.1 训练与推理显存精确估算公式

规划机器预算前，先按[第 33 章](../part10-hardware-parallel/chapter33/README.md)与[第 34 章](../part11-preference-verification/chapter34/README.md)的记账口径拆分静态常驻显存。设模型总参数量为 $P$，约定 $1\;\mathrm{GB} = 10^9\;\mathrm{Bytes}$，$1\;\mathrm{GiB} = 2^{30}\;\mathrm{Bytes} \approx 1.074\;\mathrm{GB}$。

1. **全量微调（BF16 混合精度 + FP32 AdamW 优化器）**：
   - BF16 前向计算权重：$2P$
   - 梯度（BF16 保存或 FP32 累加）：$2P \sim 4P$
   - 优化器状态（FP32 主权重 $4P$ + 一阶矩 $m$ $4P$ + 二阶矩 $v$ $4P$）：$12P$
   - 静态状态合计：

$$
M_{\mathrm{FullFT,static}} \approx 16P \sim 18P\;\mathrm{Bytes}.
$$

2. **LoRA 微调（冻结 BF16 基座 + FP32 可训练低秩适配器）**：设可训练 LoRA 参数占总参数比例为 $\rho = P_{\mathrm{lora}} / P$（例如在注意力与 FFN 投影上施加 $r=16$，典型 $\rho \in [0.002, 0.02]$），只有适配器维护梯度与 AdamW 优化器状态：

$$
M_{\mathrm{LoRA,static}} \approx 2P + 16\rho P\;\mathrm{Bytes}.
$$

3. **QLoRA 微调（4-bit NF4/INT4 分组量化冻结基座 + BF16 计算反量化）**：连同双重量化缩放元数据在内，4-bit 基座每参数约占 $0.52 \sim 0.55$ 字节：

$$
M_{\mathrm{QLoRA,static}} \approx 0.55P + 16\rho P\;\mathrm{Bytes}.
$$

> **不要遗漏动态激活显存 $M_{\mathrm{act}}$**：上述三式仅统计**模型状态静态常驻量**。训练时还需叠加中间激活（与微批量大小 $b_{\mathrm{micro}}$、序列长度 $S$、层数 $L$ 和词表 logits 峰值成正比）。开启**激活重计算（Gradient Checkpointing）**与 **FlashAttention** 可把激活显存从 $O(L \cdot S^2)$ 压至接近 $O(L \cdot b_{\mathrm{micro}} \cdot S \cdot d)$ 级别；此外还需为 CUDA 上下文与通信缓冲预留 $1 \sim 3\;\mathrm{GiB}$ 安全余量。

4. **推理部署总显存**：

$$
M_{\mathrm{infer}} = b_w P + B \cdot 2 L H_{\mathrm{kv}} d_h S b_{\mathrm{kv}} + M_{\mathrm{act/graph}}.
$$

下表直接由上述解析公式算得静态模型状态体积（不含动态激活、KV 缓存与框架通信缓冲，便于快速评估最低硬件档位）：

| 场景（按解析公式估算静态状态，假设 $\rho = 0.01$ 即 1%） | 每参数系数 | 8B 稠密模型（$P = 8 \times 10^9$） | 70B 稠密模型（$P = 7 \times 10^{10}$） | 典型单机/多卡起步形态 |
|---|---|---|---|---|
| **全量微调（BF16 + FP32 AdamW）** | $16\;\mathrm{B/param}$ | 约 $128\;\mathrm{GB}$ | 约 $1120\;\mathrm{GB}$ | 8B 需多卡 FSDP/ZeRO；70B 需多机 3D/FSDP2 |
| **LoRA（BF16 基座）** | $\approx 2.16\;\mathrm{B/param}$ | 约 $17.3\;\mathrm{GB}$ | 约 $151\;\mathrm{GB}$ | 8B 可单张 24 GB 卡（开重计算）；70B 需多卡 |
| **QLoRA（4-bit 冻结基座）** | $\approx 0.71\;\mathrm{B/param}$ | 约 $5.7\;\mathrm{GB}$ | 约 $49.7\;\mathrm{GB}$ | 8B 可在 12–16 GB 消费卡起步；70B 可单张 80 GB 卡起步 |
| **推理权重（BF16）** | $2\;\mathrm{B/param}$ | 约 $16.0\;\mathrm{GB}$ | 约 $140\;\mathrm{GB}$ | 8B 单卡 24 GB；70B 需 2–4 张 80 GB 卡 |
| **推理权重（FP8）** | $1\;\mathrm{B/param}$ | 约 $8.0\;\mathrm{GB}$ | 约 $70\;\mathrm{GB}$ | 8B 单卡 16–24 GB 高并发；70B 可 2 卡 80 GB 留足 KV |
| **推理权重（W4A16 分组量化）** | $\approx 0.52\;\mathrm{B/param}$ | 约 $4.2\;\mathrm{GB}$ | 约 $36.4\;\mathrm{GB}$ | 8B 可 8 GB 显卡或笔记本运行；70B 可单卡 48–80 GB |

### 5.2 主流开源微调与分布式训练工具矩阵

| 工具 | 核心定位 | 技术亮点 | 最佳适用场景 | 局限与注意点 |
|---|---|---|---|---|
| **Unsloth** | 单卡极速轻量微调（LoRA/QLoRA/GRPO） | 手写 Triton 融合核函数（RoPE、RMSNorm、交叉熵与 LoRA 反向传播），显著压低激活峰值与加速单卡训练 | 个人开发者、教学实验、单卡 16–24 GB 快速微调主流开源模型 | 深度绑定特定已适配模型架构；超大规模多机预训练并非其目标 |
| **LLaMA-Factory** | 声明式一体化微调平台 | 通过 YAML / WebUI 统一覆盖 SFT、LoRA/QLoRA、DPO、KTO、ORPO 与数百个开源模型对话模板，内置数据配比与评测脚本 | 团队标准化业务指令微调、快速做基线对照与多模型切换 | 自定义前沿损失函数或复杂多轮环境交互不如底层框架灵活 |
| **TRL（Hugging Face）** | 标准化后训练算法库 | 提供模块化 `SFTTrainer`、`DPOTrainer`、`GRPOTrainer` 与 `RewardTrainer`，无缝对接 Transformers、PEFT、Accelerate 与 vLLM 采样 | 研究复现、定制化偏好对齐与中等规模 RLVR 实验 | 规模扩展到超长上下文多机异步 RL 时常需迁移至 verl / OpenRLHF |
| **PyTorch FSDP2** | PyTorch 原生分片数据并行 | 基于 `DTensor` 的**逐参数分片（Per-Parameter Sharding）**，取代 FSDP1 扁平参数打包，原生兼容 `torch.compile`、混合精度、冻结参数（LoRA）与 TP 组合 | 中大规模全量微调、持续预训练、希望保持纯 PyTorch 生态的团队 | 超大规模集群（含复杂 PP/EP 流水线编排）需配合 TorchTitan 或高层调度器 |
| **Megatron-LM / Megatron-Core** | 工业级多维分布式训练引擎 | 完整支持 DP + TP + PP + CP（上下文并行）+ EP（专家并行）的 5D 组合并行与融合 Transformer Engine（FP8） | 百亿至千亿稠密/MoE 模型的从零预训练与大规模多机全量微调 | 配置门槛与代码侵入性高，对集群拓扑与集合通信（NCCL/IB）调优要求严格 |

### 5.3 主流开源推理与部署工具矩阵

| 工具 | 核心定位 | 关键架构特性 | 最佳适用场景 | 局限与注意点 |
|---|---|---|---|---|
| **Ollama** | 个人设备与本地开发一键模型运行器 | 底层封装 llama.cpp / MLX 运行时，提供类 Docker 的模型拉取、GGUF 量化管理与 OpenAI 兼容本地 API | 个人笔记/代码助手、离线隐私部署、本地 Agent 原型联调 | 并非面向高并发多租户服务设计，缺少深度分布式 PD 分离与细粒度 SLO 调度 |
| **vLLM** | 通用高并发生产级 LLM 推理引擎 | PagedAttention + Continuous Batching + Chunked Prefill + 自动前缀缓存（APC）+ 动态多 LoRA 服务 + 广泛量化后端（FP8/AWQ/GPTQ/NVFP4） | 企业级通用在线推理服务、多租户多适配器（Multi-LoRA）部署、快速适配最新开源模型 | 高度定制化提示树/复杂结构化流控需结合专门解码后端调优 |
| **SGLang** | 高吞吐前缀复用与结构化推理引擎 | RadixAttention 前缀树缓存 + 缓存感知调度 + 压缩有限状态机（零开销 JSON/正则约束解码）+ 原生 PD 分离与大规模 MoE EP 优化 | 多轮 Agent 工作流、共享长系统提示、Tree-of-Thoughts 采样、强结构化输出与超大 MoE 集群 | 高级特性（PD 分离、DP Attention）对网络互联与运维可观测性有较高要求 |

### 5.4 生产部署关键参数与 Roofline / KV 预算映射

无论是启动 vLLM 还是 SGLang，绝大多数线上事故都源于照搬默认启动参数而忽视了 KV 容量与分块预算的数学约束。以下对照表展示了核心引擎开关对应的物理含义（具体 CLI 旗标名随版本演进，应以所装版本文档为准）：

```yaml
# 生产推理引擎关键运行参数配置模型（概念对照模板）
engine_serving_profile:
  model_precision: "fp8"                # 决定权重字节 bw 与是否命中原生 FP8 Tensor Core
  kv_cache_dtype: "fp8_e4m3"            # 决定 b_kv：由 2B 降至 1B，同等显存下 KV 槽位翻倍
  gpu_memory_utilization: 0.90          # 预留 ~10% 给 CUDA Graph、临时激活与 NCCL 缓冲
  max_model_len: 16384                  # 限制单请求 S 上界，避免异常长输入瞬间耗尽物理块池
  chunked_prefill:
    enabled: true
    max_num_batched_tokens: 1024        # T_budget：平衡单步 ITL 上界与分块重复读 KV 开销
  prefix_caching:
    enabled: true                       # 开启 APC / RadixAttention，要求业务层固定 L1 静态前缀
  concurrency_guard:
    max_num_seqs: 64                    # 根据可用 KV 池总槽位 / 典型请求平均长度反推设定
```

---

## 6. 常见工程失效模式与上线核查清单

### 6.1 典型失效模式诊断表

| 线上现象 | 根因机制 | 快速诊断信号 | 工程修复策略 |
|---|---|---|---|
| **TTFT 正常，但流式输出周期性卡顿（TPOT 尖峰）** | 长提示整块 Prefill 抢占正在解码的批次（Head-of-Line Blocking） | ITL P99 远高于 P50，且毛刺时刻恰好与长提示到达时间重合 | 启用 Chunked Prefill 并收紧单步 `T_budget`；高负载下拆分为 PD 分离池 |
| **开启前缀缓存后命中率几乎为 0%** | 业务侧在系统提示开头插入动态时间戳、随机 `request_id`，或每次请求工具 JSON Schema 键序变动 | 引擎日志中 `prefix_cache_hit_rate` 持续接近 0，且每轮 TTFT 随历史线性飙升 | 将上下文按不可变前缀分层（参见[专题一](context-engineering.md)），对工具定义做确定性字典序序列化，集群入口启用前缀感知路由 |
| **高并发下频繁触发 KV 抢占/重算风暴** | `max_num_seqs` 或 `max_model_len` 远超物理块池承载能力，运行中请求被反复换出或丢弃重算 | GPU KV 块使用率长期卡在 99%–100%，`num_preemptions` 持续攀升，有效吞吐反降 | 用 $M_{\mathrm{KV}}$ 公式按真实长度分布重新核定并发上限；开启 FP8 KV；配置入口限流与队列背压 |
| **W4 量化后模型对话流畅但 JSON/工具调用频繁出错** | 激活离群值导致粗粒度量化误差放大，或把敏感层（`lm_head`、MoE Router、首尾层）一并 4-bit 量化 | 固定前缀下 Top-1 与 Top-2 词元 logit 间隔翻转率升高（第 37.0.B 节判据），格式解析失败率跳升 | 改用分组量化（$g \le 128$）配合 AWQ/GPTQ/旋转平滑；保留 `lm_head` 与 Router 为 BF16/FP16；在线配合约束解码 |
| **LoRA 合并上线后效果不如训练评测时** | 合并时未正确乘以 $\alpha / r$，或直接将 LoRA 合并到已 4-bit 量化的反量化权重上引入二次舍入误差 | 相同测试提示下，合并前后模型输出 logits 最大绝对误差显著大于浮点舍入量级 | 始终在原始 BF16/FP16 基座权重上执行 $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA$ 合并（参见 `Lab 06` 恒等校验），再按需做合并后量化校准 |

### 6.2 微调与推理上线核查清单

- [ ] **显存账本核算**：上线前用公式核对 $M_{\mathrm{weight}} + B \cdot M_{\mathrm{KV}}(S) + M_{\mathrm{act/graph}}$，确认在 P95 序列长度与峰值并发下 KV 池仍有 15%–20% 缓冲余量，不触发抢占风暴。
- [ ] **精度回归门槛**：任何量化或 LoRA 合并产物上线前，在固定校验前缀集上对比原模型 logits 间隔变化、结构化 JSON 解析率与核心任务指标，严禁只凭目测一两条对话即放行。
- [ ] **前缀缓存友好性**：确认系统提示、安全约束与工具定义严格置顶且字节级确定，开启引擎前缀缓存并监控线上实际命中率。
- [ ] **双 SLO 压测**：按真实业务输入/输出长度分布（而非固定短句）分别压测 TTFT P95 与 TPOT/ITL P95，验证 Chunked Prefill 预算与过载拒绝策略按预期触发。
- [ ] **微调基线卫生**：使用 LoRA/QLoRA 时确认冻结基座确实无梯度写入、LoRA 零初始化（$B = 0$）起步等价于原模型，并保留原通用能力回归集防止灾难性遗忘（详见[第 34.7 节](../part11-preference-verification/chapter34/34-07.md)）。

---

[返回前沿工程专题总览](../frontier-engineering.md) · [下一专题：专题五 生产级全栈 RAG 架构与评测闭环](fullstack-rag.md) · [白盒子实战实验指南](../labs-guide.md) · [返回完整目录](../contents.md)
