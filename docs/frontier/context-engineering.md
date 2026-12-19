# 专题一：上下文工程、Prompt Caching 与长程记忆治理

> **专题导读**：本专题衔接 [前沿工程专题总览](../frontier-engineering.md)，聚焦多轮工具调用、长文档推理与长程智能体任务中的**上下文编译、前缀缓存经济学与记忆治理**。正文全部公式与算例均为解析推导与机制拆解，不虚构任何 GPU 延迟曲线或榜单实测数字。
>
> **教材回查**：[第 28 章 使用预训练语言模型](../part09-language-models/chapter28/README.md) · [第 39 章 推理服务系统](../part12-compression-inference/chapter39/README.md) · [第 41 章 智能体与工具使用](../part13-agents-reasoning/chapter41/README.md) · [第 42 章 检索、上下文与长期记忆](../part13-agents-reasoning/chapter42/README.md)
>
> **白盒子实验**：[白盒子实战实验指南](../labs-guide.md) · [`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py) · [`labs/03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py)

---

## 1. 从提示词工程到上下文工程

单轮问答时代的核心工作是**提示词工程（Prompt Engineering）**：固定一次前向调用，精心打磨指令措辞与少样本示例，构造从问题到提示词的静态映射 $x \mapsto T(x)$，以提高单次采样分布 $p_\theta(y \mid T(x))$ 的输出质量（参见 [第 28.3 节 提示与上下文学习](../part09-language-models/chapter28/28-04.md)）。

进入多轮工具调用、长文档分析与自主编码阶段后，系统的瓶颈从「一句话怎么写得更清楚」转向了**上下文工程（Context Engineering）**：在有限的上下文窗口 $W_{\max}$、有限的费用与延迟预算下，如何在每一个决策轮次 $m = 1, \dots, T$，动态决定**把哪些信息送入模型可见窗口、按什么顺序排列、何时掩码或压实、哪些状态必须外置到持久存储**。

沿用 [第 41.3 节 智能体循环与执行框架](../part13-agents-reasoning/chapter41/41-03.md) 的状态区分，一个生产级智能体在任意第 $m$ 轮至少同时存在三个不同对象：

1. **环境状态（Environment State）** $s_m$：代码仓库工作树、数据库记录或外部服务当前真实状态；
2. **完整事件记录（Event Log）** $E_m$：从任务开始累积的全部动作、工具返回、审批记录与错误码（只追加、可审计）；
3. **工作上下文（Working Context）** $h_m$：本轮实际序列化并送入语言模型推理引擎的词元序列。

上下文工程的本质，是设计一个确定性或半确定性的**上下文编译器（Context Compiler）** $\Phi$：

$$
h_m = \Phi\!\left(E_m,\; \mathcal{M}_m,\; B_m\right), \qquad |h_m| \le W_{\max},
$$

其中 $\mathcal{M}_m$ 是外部持久记忆与检索存储（文件系统、向量/全文索引、技能库），$B_m$ 是剩余预算与策略配置。理想编译器需要在三个互相拉扯的目标之间求取帕累托平衡：

- **决策充分性**：保留足以支撑下一步正确动作的约束、反例、版本与证据；
- **注意力信噪比**：剔除过期的长日志与无关干扰片段，防止有效上下文退化；
- **前缀稳定性**：最大化跨轮次的 KV Prefix Cache 命中率，避免把多轮代理推入二次方成本陷阱。

| 对比维度 | 提示词工程（Prompt Engineering） | 上下文工程（Context Engineering） |
|---|---|---|
| **优化对象** | 单条静态提示词模板 $T(x)$ | 跨多轮动态演化的上下文编译策略 $\Phi(E_m, \mathcal{M}_m, B_m)$ |
| **状态视角** | 无状态单次映射 | 严格区分环境状态 $s_m$、审计记录 $E_m$ 与模型可见视图 $h_m$ |
| **核心瓶颈** | 指令歧义、格式遵循、少样本分布 | 窗口溢出、注意力稀释（Context Rot）、前缀缓存失效、记忆陈旧 |
| **与推理引擎关系** | 基本解耦，关注单次输出质量 | 强耦合 KV Prefix Cache 页边界、TTFT 与多轮计费结构 |
| **典型工程手段** | 角色设定、思维链引导、输出格式示范 | L1–L5 分层、观察掩码、纪元压实、文件外置、按需技能披露 |
| **关键评估指标** | 单轮准确率、格式通过率 | 长程任务成功率、前缀命中率、总有效读取词元、状态恢复一致性 |

---

## 2. 面向 KV Prefix Caching 的 L1–L5 上下文分层架构

### 2.1 因果注意力决定缓存复用是「严格前缀」语义

在标准因果解码器（Decoder-Only Transformer）中，位置 $j$ 的键向量 $\mathbf{k}_j$ 与值向量 $\mathbf{v}_j$ 仅依赖前缀词元 $x_{1:j}$ 及其位置编码。推理引擎（如 vLLM 的 Automatic Prefix Caching 与 SGLang 的 RadixAttention，详见 [第 39.4 节 前缀缓存与共享前缀工作负载](../part12-compression-inference/chapter39/39-04.md)）通常按固定页大小 $B_{\mathrm{page}}$（如 16 或 64 个词元）切分 KV 缓存，并按递推页哈希索引：

$$
h_0 = H(z), \qquad h_j = H\!\left(h_{j-1},\; x_{(j-1)B_{\mathrm{page}}+1 : j B_{\mathrm{page}}}\right),
$$

其中 $z$ 编码模型权重版本、适配器标识、注意力配置与租户隔离盐值。

这一递推关系蕴含一条铁律：**只要位置 $p$ 发生哪怕一个词元的插入、删除、改写或 JSON 键顺序抖动，从页号 $\lfloor (p-1)/B_{\mathrm{page}} \rfloor + 1$ 开始的全部后续 KV 缓存页都将立刻失效。** 即使后半段有 20,000 个词元字面完全一致，引擎也必须重新预填充（Prefill）。

因此，上下文组装必须遵循「**越稳定越靠前，越易变越靠后**」的拓扑原则，将上下文划分为 **L1–L5 五个功能层**：

```mermaid
flowchart TD
    subgraph PREFIX["高命中 KV 前缀区（尽量只追加、避免中间改写）"]
        L1["L1 静态前缀<br/>系统指令 / 安全边界 / 规范化工具 Schema"]
        L2["L2 会话与任务锚点<br/>用户角色 / 目标契约 / 权限与版本锁定"]
        L3["L3 外部证据与结构化记忆<br/>带来源 ID 与版本号的检索切片 / 纪元检查点"]
        L1 --> L2 --> L3
    end

    subgraph TAIL["动态工作尾区（逐轮演进）"]
        L5["L5 历史压缩与掩码区<br/>旧轮次动作保留 + 大体积观察替换为外部指针"]
        L4["L4 近期完整轨迹<br/>最近 k 轮原始思考、工具调用与完整观察"]
        L5 --> L4
    end

    EXT["外部持久存储（磁盘 / 状态库）<br/>完整事件日志 E_m / 原始大观察文件 / PLAN.md"]

    L3 --> L5
    L4 -->|"超出高水位 W_hi 触发纪元压实"| EXT
    EXT -->|"按来源 ID / 文件路径按需回读"| L3
    L4 -->|"送入推理引擎 Prefill + Decode"| LLM["语言模型前向推理"]
```

### 2.2 L1–L5 各层职责与缓存策略

| 层级 | 核心内容 | 变化频率 | 缓存与工程约束 |
|---|---|---|---|
| **L1 静态前缀** | 系统提示词、安全红线、输出协议、工具定义 JSON Schema | 跨会话几乎不变 | 严格冻结字节序：工具列表固定排序、JSON 键 `sort_keys=True`、**严禁注入动态时间戳/随机请求 ID** |
| **L2 会话约束** | 用户身份、任务目标、不可违背的业务规则、已确认的委托版本 | 单任务内不变 | 紧随 L1 放置；任何截断、掩码或压实操作都将其标记为**不可驱逐（Pinned）** |
| **L3 外部证据** | RAG 检索片段、代码切片、跨纪元结构化摘要、已加载技能正文 | 随检索或纪元更新 | 每段附 `source_id`、`version` 与摘要哈希；同一纪元内新检索结果优先以**增量追加**方式进入，避免覆盖前缀 |
| **L5 历史压缩区** | 较早轮次的调用骨架、观察掩码占位符或周期性检查点摘要 | 触达高水位时成批更新 | 绝不在每一轮都改写旧消息；按**纪元（Epoch）**成批压实，将缓存重建开销摊销到多轮 |
| **L4 近期轨迹** | 最近 $k$ 轮助手发言、工具参数与完整原始返回值 | 每轮末尾追加 | 完整保留原始报错、行号与数值细节，保证局部因果推理与调试闭环不失真 |

### 2.3 两个最隐蔽的「前缀杀手」

1. **在 L1 中注入动态元数据**：不少应用习惯在 System Prompt 顶部写入「当前时间：`2026-05-01 14:23:09`」或「会话状态：第 4 轮 / 剩余 6 轮」。这会使 $p$ 落在第一页，导致每轮命中率为 $0\%$。正确做法是将精确到分钟/天的日期放在 L2 或将动态轮次状态放在本轮末尾的 `<turn_state>` 尾缀中。
2. **动态增删工具定义列表**：部分框架按当前状态机把不可用工具从 L1 的 `tools` 数组中删去。工具表一变，整个 L1 前缀全部作废。更优的工程实践是**保持 L1 工具表静态不变**，在执行期通过 Harness 权限门控或约束解码掩码（Logit Masking）禁止调用当前阶段不可用的工具。

---

## 3. 前缀命中的成本与延迟解析模型

### 3.1 多轮只追加会话的二次方读取规模

设静态前缀（L1 + L2）长度为 $c_0$ 个词元，智能体共执行 $T$ 轮模型调用。第 $s$ 轮产生的助手发言长度与工具观察长度之和为 $\Delta_s = a_s + o_s$（角色标记等模板开销并入对应段）。在**只追加（Append-Only）**模式下，第 $t$ 轮的输入长度为：

$$
c_t = c_0 + \sum_{s=1}^{t-1} \Delta_s, \qquad t = 1, \dots, T.
$$

整个回合向模型发送的累计输入词元总量为（与 [第 41.3.6 节](../part13-agents-reasoning/chapter41/41-03.md) 一致）：

$$
P_{\mathrm{all}} = \sum_{t=1}^{T} c_t = T c_0 + \sum_{s=1}^{T-1} (T - s)\Delta_s.
$$

当每轮增量均为常数 $\Delta$ 时，该式化简为：

$$
P_{\mathrm{all}} = T c_0 + \frac{T(T - 1)}{2}\,\Delta.
$$

可见，第一轮返回的一条 2,000 词元工具日志，会在后续 $T - 1$ 轮中被反复送入模型；总输入量随轮数 $T$ 呈**二次方增长 $O(T^2)$**。

### 3.2 计算量与首词元延迟（TTFT）节省模型

在启用分页前缀缓存（页长 $B_{\mathrm{page}}$）且前缀未遭驱逐或改写时，第 $t$ 轮（$t \ge 2$）可跳过的已缓存前缀长度为：

$$
h_t = B_{\mathrm{page}} \left\lfloor \frac{c_{t-1} - 1}{B_{\mathrm{page}}} \right\rfloor \approx c_{t-1},
$$

待新计算的后缀行数仅为 $q_t = c_t - h_t \approx \Delta_{t-1}$。

记模型单层非嵌入权重为 $N$，层数为 $L$，注意力隐藏宽度为 $d_{\mathrm{model}}$（忽略常数项系数差异，沿用 [第 39.4.3 节](../part12-compression-inference/chapter39/39-04.md) 的配对计数）：

- **无前缀缓存时**，第 $t$ 轮预填充的线性层计算量约为 $2 N c_t$，每头因果注意力配对数为 $\frac{c_t(c_t+1)}{2}$；
- **命中长度 $h_t$ 后**，线性层计算量降至 $2 N q_t$（节省比例 $h_t / c_t$），注意力配对数降至：

$$
\frac{c_t(c_t+1) - h_t(h_t+1)}{2} = h_t q_t + \frac{q_t(q_t+1)}{2}.
$$

其中第一项 $h_t q_t$ 是新后缀查询向量对历史缓存键值的交叉读取，第二项是后缀内部的因果注意力。由此可得第 $t$ 轮首词元延迟（TTFT）的分解近似：

$$
\mathrm{TTFT}_t \approx t_{\mathrm{queue}} + \frac{2 N q_t + 2 L d_{\mathrm{model}}\!\left(h_t q_t + \frac{q_t^2}{2}\right)}{C_{\mathrm{eff}}} + \frac{\mathrm{Bytes}_{\mathrm{KV}}(h_t)}{\mathrm{BW}_{\mathrm{mem}}},
$$

其中 $C_{\mathrm{eff}}$ 为设备有效算力，$\mathrm{BW}_{\mathrm{mem}}$ 为显存或分层缓存读取带宽，$\mathrm{Bytes}_{\mathrm{KV}}(h_t)$ 为命中的前缀 KV 体积。虽然长前缀的 KV 读取仍占用一定带宽，但因为无需再为 $h_t$ 行重算庞大的前馈网络（FFN）与 QKV 投影矩阵乘法，当 $q_t \ll c_t$ 时，预填充计算瓶颈被大幅消除。

### 3.3 计费节省解析算例（参数化推导）

设基础输入词元单价为 $p_{\mathrm{in}}$，缓存命中读取折扣系数为 $\alpha_r \in (0, 1)$（主流推理服务与云端 API 通常落在 $0.1$–$0.25$ 区间），缓存写入系数为 $\alpha_w \ge 1$（自建 vLLM/SGLang 对应计算等价系数 $\alpha_w = 1.0$；部分托管 API 对显式缓存写入收取如 $\alpha_w = 1.25$ 的溢价）。

构造如下**纯解析算例**以量化差异：设 $c_0 = 4{,}000$ 词元，每轮新增 $\Delta = 1{,}000$ 词元，共 $T = 10$ 轮，忽略页边界取整零头，取 $\alpha_r = 0.1$。

1. **累计输入词元总量**：

    $$
    P_{\mathrm{all}} = 10 \times 4{,}000 + \frac{10 \times 9}{2} \times 1{,}000 = 85{,}000\;\text{tokens}.
    $$

2. **新增写入词元（冷启动第 1 轮）**：

    $$
    P_{\mathrm{write}} = c_0 + (T - 1)\Delta = 4{,}000 + 9 \times 1{,}000 = 13{,}000\;\text{tokens}.
    $$

3. **缓存命中读取词元**：

    $$
    P_{\mathrm{hit}} = P_{\mathrm{all}} - P_{\mathrm{write}} = 72{,}000\;\text{tokens}, \qquad \text{总前缀命中率} = \frac{72{,}000}{85{,}000} \approx 84.7\%.
    $$

按基础单价 $p_{\mathrm{in}}$ 归一化，不同工程策略的总输入成本对照如下：

| 策略情景 | 写入词元 $P_{\mathrm{write}}$ | 命中词元 $P_{\mathrm{hit}}$ | 等效输入费用（单位：$p_{\mathrm{in}}$） | 相对「前缀失效」节省比例 |
|---|---:|---:|---:|---:|
| **A. 每轮破坏 L1 前缀**（如动态时间戳） | $85{,}000$ | $0$ | $85{,}000$ | $0\%$（基准） |
| **B. 仅 L1/L2 命中，每轮改写历史区** | $49{,}000$ | $36{,}000$ | $52{,}600$（$\alpha_w=1.0$） | $38.1\%$ |
| **C. 全链路只追加缓存**（$\alpha_w=1.0, \alpha_r=0.1$） | $13{,}000$ | $72{,}000$ | $20{,}200$ | $76.2\%$（约 $4.21\times$ 降本） |
| **D. 全链路只追加缓存**（$\alpha_w=1.25, \alpha_r=0.1$） | $13{,}000$ | $72{,}000$ | $23{,}450$ | $72.4\%$（约 $3.62\times$ 降本） |

### 3.4 压实操作破坏缓存的盈亏平衡条件

如果为了缩短上下文，在第 $t^*$ 轮保持 L1/L2 固定前缀 $c_{\mathrm{pin}}$ 不动，将已缓存的旧历史区 $H_{\mathrm{old}}$ 压实为长度更短的摘要 $H_{\mathrm{new}}$（缩减量 $\Delta_{\mathrm{cut}} = H_{\mathrm{old}} - H_{\mathrm{new}} > 0$），且本次压实消耗额外摘要费用 $C_{\mathrm{sum}}$，此后回合还剩余 $R$ 轮调用（含压实后的第一轮）。

- **不压实**：$H_{\mathrm{old}}$ 在剩余 $R$ 轮均命中缓存，费用为 $R\,\alpha_r H_{\mathrm{old}}\,p_{\mathrm{in}}$；
- **立刻压实**：$c_{\mathrm{pin}}$ 继续命中缓存，但新生成的 $H_{\mathrm{new}}$ 在首轮必须重新写入（费用 $\alpha_w H_{\mathrm{new}}\,p_{\mathrm{in}}$），并在余下 $R - 1$ 轮命中缓存（费用 $(R - 1)\alpha_r H_{\mathrm{new}}\,p_{\mathrm{in}}$），另加摘要本身费用 $C_{\mathrm{sum}}$。

单从词元计费角度看，压实划算当且仅当满足**盈亏平衡不等式**：

$$
R\,\alpha_r\,(H_{\mathrm{old}} - H_{\mathrm{new}}) > (\alpha_w - \alpha_r) H_{\mathrm{new}} + \frac{C_{\mathrm{sum}}}{p_{\mathrm{in}}}.
$$

这一不等式直接导出两条重要工程纪律：

1. **禁止每轮滑动窗口式改写**：若每轮都截掉最早一轮并微调前缀（等价于 $R = 1$ 且 $H_{\mathrm{new}} \approx H_{\mathrm{old}}$），左侧节省几乎为零，右侧重建惩罚 $(\alpha_w - \alpha_r)H_{\mathrm{new}}$ 却每轮重复支付，反而比只追加更贵、更慢（这与 [第 39.4.4 节](../part12-compression-inference/chapter39/39-04.md) 的表 39.4 结论完全一致）。
2. **采用双水位纪元压实（High/Low-Water Epoch Compaction）**：在上下文未超过高水位 $W_{\mathrm{hi}}$（例如 $70\%$ 有效窗口）前，坚持严格只追加以吃满前缀缓存；一旦越过 $W_{\mathrm{hi}}$，一次性将历史压实到低水位 $W_{\mathrm{lo}}$（例如 $25\%$–$30\%$ 窗口），使 $H_{\mathrm{old}} - H_{\mathrm{new}}$ 足够大，并让新的缓存前缀在接下来的一个完整纪元（$R \gg 1$）内持续复用。

---

## 4. 长上下文失效模式：Context Rot 与 Lost-in-the-Middle

即便模型标称支持 $128\mathrm{K}$ 或 $1\mathrm{M}$ 词元窗口，生产实践反复表明：**标称窗口上限 $W_{\max}$ 不等于有效推理窗口 $W_{\mathrm{eff}}$。** 随着多轮交互把海量检索文档、过时代码、冗长报错和试错残骸塞入上下文，模型推理准确率、约束遵循度与工具选择精度会出现系统性退化，这一现象被称为**上下文腐化（Context Rot）**。

### 4.1 注意力稀释与中间信息迷失（Lost-in-the-Middle）的机理

从注意力机制的数学形式可以直观看清原因。设查询向量 $\mathbf{q}$ 对应的目标关键证据位置得分为 $s^*$，其余正常上下文的配分函数贡献为 $Z_0$。当上下文中混入 $M$ 个与当前决策无关、但具有非零背景相似度得分 $s_d$ 的干扰词元时，目标证据获得的 Softmax 注意力权重从 $w_0$ 衰减为 $w_M$：

$$
w_0 = \frac{e^{s^*}}{e^{s^*} + Z_0} \quad \longrightarrow \quad w_M = \frac{e^{s^*}}{e^{s^*} + Z_0 + M e^{s_d}}.
$$

只要干扰词元数 $M$ 足够大，即使单条干扰得分 $s_d < s^*$，分母中的线性累积项 $M e^{s_d}$ 仍会系统性压低目标证据的注意力权重，使表示向量被背景噪声淹没。叠加因果掩码造成的位置不对称性、首部注意力汇聚（Attention Sink）效应以及旋转位置编码（RoPE）在极长相对距离上的高频衰减（参见 [第 10A 节 相对位置、旋转编码与长度外推](../part03-sequences-attention/chapter10/10-05.md)），模型往往表现出明显的 **U 型召回敏感度（Lost-in-the-Middle）**：对窗口最前端（L1/L2）与最末尾（L4）信息高度敏感，对夹在长历史中部的关键事实极易漏读。

### 4.2 四类典型上下文腐化失效模式

| 失效模式 | 典型诱因 | 观测症状 | 工程防线 |
|---|---|---|---|
| **前缀污染（Prefix Poisoning）** | L1 中混入每轮变化的字段或过长无效规则 | 前缀命中率骤降、TTFT 翻倍、系统指令权重被冲淡 | 强制计算并监控 L1 `prefix_hash`，剥离一切动态字段 |
| **噪声淹没（Distractor Pollution）** | 将整份数千行日志、未裁剪 HTML 或整库文件直接塞入观察 | 模型忽略关键报错行、回答泛化空洞、出现幻觉引用 | 执行器返回头尾截断 + 退出码 + 外部全文路径，禁止裸倒原始大日志 |
| **版本冲突（Stale-Evidence Contradiction）** | 同一文件或手册的新旧两版内容同时留在上下文且无版本戳 | 模型沿用早先旧结论，或在两版数值间摇摆（参见 [第 42 章](../part13-agents-reasoning/chapter42/README.md) 排期更新问题） | 证据强制携带 `(source_id, version, superseded_by)` 元数据，旧版在纪元压实中显式失效 |
| **错误锚定（Error-Loop Anchoring）** | 连续多轮失败轨迹与相同错误补丁反复保留在 L4/L5 | 模型受上下文内少样本模仿偏差诱导，不断重复同一类错误修改 | 压实检查点中显式单列「已证伪假设及反例」，折叠重复失败堆栈 |

---

## 5. 上下文缩减三大策略：Observation Masking vs Summarization vs Compaction

当上下文长度逼近预算阈值，需要缩减历史区体积时，工程上有三种主流机制。它们在成本、保真度、可恢复性与缓存影响上存在本质权衡。

| 策略 | 工作机制 | 额外模型调用 | 信息保真度 | 原始细节可恢复性 | 主要风险与适用边界 |
|---|---|---|---|---|---|
| **观察掩码（Observation Masking）** | 保留所有轮次的助手推理与工具调用参数，仅把超过保留窗口 $k$ 且长度大于阈值 $\tau$ 的旧 `tool` 输出替换为结构化占位符 | **无**（纯确定性字符串替换） | 完整保留决策链，丢弃旧大观察正文 | **高**（占位符含 `obs_id` 与磁盘路径，可按需重读） | 若阈值 $\tau$ 过小，可能误掩体积虽小但承载唯一关键数值的观察（如返回 `{"edition": "B17"}`） |
| **语义摘要（Summarization）** | 调用 LLM 将早期连续多轮对话压缩为一段自然语言总结，替换原历史 | **有**（需一次摘要推理） | 擅长跨多轮提炼高层结论 | **低**（有损压缩，易丢失精确行号、哈希、错误码与反例方向） | 摘要模型本身可能引入幻觉，把两种要求不同后续动作的历史压成同一句话（参见 [第 41.3.5 节](../part13-agents-reasoning/chapter41/41-03.md)） |
| **结构化压实（Compaction）** | 在纪元边界将完整日志归档至磁盘，结合规则剪枝与**固定 Schema 检查点**重建紧凑工作上下文 | **低频有**（仅跨高水位 $W_{\mathrm{hi}}$ 时触发） | 高（强制保留约束、已证伪假设、文件改动清单与待办项） | **高**（完整日志 $E_m$ 与产物均持久归档） | Schema 设计需贴合任务领域；需与双水位机制配合避免频繁失效前缀缓存 |

### 5.1 结构化压实检查点的最小 Schema 约定

判断一份摘要或压实检查点是否合格，有一个极其锋利的工程判据（呼应 [第 41.3.5 节](../part13-agents-reasoning/chapter41/41-03.md)）：**找两条要求不同下一步动作的历史，看压实器是否把它们压成了同一句话。** 例如把「`128` 张本应领 `2` 盒却算成了 `3` 盒」压成「仍有一项测试失败」，就丢失了误差方向，必然引发回归。

生产中推荐要求 Compaction 输出固定 JSON / Markdown 槽位，而非自由散文：

- `task_goal_and_constraints`：从 L2 原样拷贝的硬约束与委托版本（禁止改写）；
- `verified_facts`：已核验结论列表，每条必须附带 `source_id` 与版本；
- `artifacts_modified`：已修改文件路径、符号与当前验证状态；
- `rejected_hypotheses`：已排除方案及其**具体反例证据**（防止重走死路）；
- `open_next_steps`：尚未完成的具体子目标与待验证问题；
- `archive_pointer`：完整原始轨迹 $E_m$ 的外部归档路径。

### 5.2 最小可运行示例：双水位纪元上下文编译器

下面给出一个仅使用 Python 标准库的自包含上下文编译器骨架，展示 L1 不可变前缀哈希校验、指针化观察掩码与双水位纪元压实如何协同工作（更完整的验证断言见 [`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py)）：

```python
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class TurnRecord:
    step: int
    role: str          # "user" | "assistant" | "tool"
    content: str
    obs_id: str | None = None
    pinned: bool = False  # 关键小观察（如关键版本号）设为 True，永不掩码


@dataclass
class EpochContextCompiler:
    system_prompt: str
    tools_schema: list[dict[str, object]]
    session_constraints: str
    keep_recent_turns: int = 4
    mask_char_threshold: int = 200
    high_water_chars: int = 4000
    event_log: list[TurnRecord] = field(default_factory=list)
    archive_store: dict[str, str] = field(default_factory=dict)
    checkpoint_summary: str = ""
    epoch_start_idx: int = 0

    def render_l1_l2_prefix(self) -> str:
        """规范化序列化 L1 + L2，确保跨轮字节级一致以命中 Prefix Cache。"""
        payload = {
            "L1_system": self.system_prompt,
            "L1_tools": sorted(self.tools_schema, key=lambda t: str(t["name"])),
            "L2_constraints": self.session_constraints,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def prefix_hash(self) -> str:
        return hashlib.sha256(self.render_l1_l2_prefix().encode("utf-8")).hexdigest()[:12]

    def append(self, role: str, content: str, pinned: bool = False) -> None:
        step = len(self.event_log) + 1
        obs_id = None
        if role == "tool" and len(content) > self.mask_char_threshold:
            obs_id = f"obs_{step:03d}"
            self.archive_store[obs_id] = content  # 原文外置归档
        self.event_log.append(TurnRecord(step, role, content, obs_id=obs_id, pinned=pinned))

    def _active_turns(self) -> list[TurnRecord]:
        return self.event_log[self.epoch_start_idx :]

    def maybe_compact_epoch(self, summary_builder) -> bool:
        """仅当活跃纪元越过高水位时成批压实，避免每轮改写破坏前缀缓存。"""
        active = self._active_turns()
        active_chars = sum(len(t.content) for t in active)
        if active_chars <= self.high_water_chars or len(active) <= self.keep_recent_turns:
            return False
        split_at = len(self.event_log) - self.keep_recent_turns
        evicted = self.event_log[self.epoch_start_idx : split_at]
        self.checkpoint_summary = summary_builder(self.checkpoint_summary, evicted)
        self.epoch_start_idx = split_at
        return True

    def compile_messages(self) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.render_l1_l2_prefix()}]
        if self.checkpoint_summary:
            messages.append({"role": "system", "content": f"[L3_EPOCH_CHECKPOINT]\n{self.checkpoint_summary}"})
        active = self._active_turns()
        mask_cutoff = max(0, len(active) - self.keep_recent_turns)
        for idx, rec in enumerate(active):
            should_mask = (
                idx < mask_cutoff
                and rec.role == "tool"
                and not rec.pinned
                and rec.obs_id is not None
            )
            if should_mask:
                preview = rec.content[:48].replace("\n", " ")
                text = (
                    f"[MASKED_OBS id={rec.obs_id} len={len(rec.content)} "
                    f"head=\"{preview}...\" hint=\"use read_artifact(id) if needed\"]"
                )
                messages.append({"role": "tool", "content": text})
            else:
                messages.append({"role": rec.role, "content": rec.content})
        return messages
```

注意上述设计中两个刻意保留的不变量：

1. **L1/L2 独立于 `event_log` 与 `checkpoint_summary`**：无论发生多少次压实或掩码，`prefix_hash()` 始终保持严格恒定，保证最昂贵的系统指令与工具 Schema 永远处于缓存热区；
2. **纪元内严格只追加**：在活跃字符数触及 `high_water_chars` 之前，若希望达到最高前缀命中，应将掩码动作也与纪元边界对齐（只在跨水位重建纪元时批量掩码/压实），而不是每进一轮就改动中间轮次的文本。

---

## 6. 多轮状态外置与长程记忆治理

如果把上下文窗口类比为计算机的**高速内存（RAM）**，那么文件系统、结构化数据库与版本化记忆索引就是**持久外存（Disk）**。长程任务不能靠把一切塞进 RAM 来维持状态，而应当建立显式的「内存—外存」换入换出机制（参见 [第 42.6 节 工作记忆、情景记忆与技能](../part13-agents-reasoning/chapter42/42-12.md) 与 [第 42.7 节 写入、更新、遗忘与记忆评估](../part13-agents-reasoning/chapter42/42-13.md)）。

```mermaid
flowchart LR
    RAM["工作上下文 RAM<br/>(L1–L5 活跃窗口)"]
    DISK["外置工作区与记忆外存 Disk<br/>PLAN.md / STATE.json / artifacts/ / 版本化记忆库"]
    SUB["子智能体独立上下文<br/>(隔离大体积检索与日志排查)"]

    RAM -->|"1. 大观察落盘 + 写回指针"| DISK
    RAM -->|"2. 显式更新计划与检查点"| DISK
    DISK -->|"3. 按 ID / grep / 行号按需调入"| RAM
    RAM -->|"4. 委派高扇出调研任务"| SUB
    SUB -->|"5. 返回紧凑结构化结论"| RAM
```

### 6.1 四类记忆的工程落点

| 记忆类型 | 认知含义 | 典型工程载体 | 治理重点 |
|---|---|---|---|
| **工作记忆（Working Memory）** | 当前决策直接依赖的活跃状态 | L1–L5 上下文窗口 | 控制有效长度 $W_{\mathrm{eff}}$、保持前缀稳定、防止噪声稀释 |
| **情景记忆（Episodic Memory）** | 历史完整轨迹、执行日志与事故回溯 | 只追加 Trace 日志与 `.scratch/obs_*.log` | 完整留存、按步骤/对象编号索引，平时不进入主窗口 |
| **语义记忆（Semantic Memory）** | 跨会话事实、用户偏好、领域知识与实体状态 | 带 `source_id / version / ttl` 的键值或检索库 | **版本校验与主动失效**：源文档更新后必须淘汰旧记忆，禁止把过时推断当永恒真理 |
| **程序性记忆（Procedural Memory）** | 可复用的操作 SOP、检查清单与脚本 | 按需加载的 `SKILL.md`（详见 [专题二](agent-harness-protocols.md)） | 元信息常驻、正文按触发渐进披露；规则文本不等于授权 |

### 6.2 三种高收益的状态外置模式

1. **显式草稿本与任务看板（`PLAN.md` / `STATE.json`）**：在多步骤长程任务开始时，让智能体在工作区维护一份结构化进度文件（记录已完成步骤、当前阻塞点、已修改文件与验证命令）。当上下文触发纪元压实甚至进程重启时，Harness 只需把最新的 `STATE.json` 注入 L3，就能零歧义地接续进度，避免「压实后忘记自己已经改到哪一步」。
2. **大观察自动落盘（Artifact Offloading）**：对超过阈值（例如 4 KB）的命令输出、搜索结果或网页正文，执行器直接写入 `.agent_scratch/obs_<step>.txt`，只向工作上下文返回元信息（状态码、总行数、前 20 行 + 末 20 行、文件路径）。模型若需核查中间某行，再主动调用 `grep` 或 `read_range` 精准读取，将 $O(N)$ 盲灌变为 $O(\log N)$ 按需取证。
3. **子智能体上下文隔离（Context Quarantine）**：把「在 200 个文件里定位某接口的所有调用点」这类读多写少的探索任务委派给独立上下文的子智能体，由其消化数万词元的中间搜索噪声，仅向主会话返回「文件路径 + 行号 + 调用摘要」的结构化清单（参见 [专题二：Agent Harness 与子智能体](agent-harness-protocols.md)）。

### 6.3 记忆写入与遗忘的四条底线

把信息写进外部记忆很容易，难的是**不让坏记忆污染未来**。生产记忆治理必须落实四项校验：

- **来源与版本绑定（Provenance Binding）**：每条写入语义记忆的条目必须记录来源对象标识、版本号与写入时间；无出处的模型自述不得直接晋升为长期事实。
- **读写分离与冲突消解**：当新检索到的权威源与既有记忆矛盾时，以更高版本或权威源为准并标记旧条目 `superseded`，而非同时保留两条矛盾记忆。
- **不可信内容隔离**：来自外部网页或第三方文档的自由文本只能以「数据」身份写入隔离区，严禁直接写入 L1 系统提示或触发权限变更（参见 [第 45.6 节](../part13-agents-reasoning/chapter45/45-06.md)）。
- **记忆效用回归评测**：建立带版本号变更的对照测试集，验证「更新源材料后，旧记忆是否被正确覆盖，且未遗忘仍然有效的长期约束」。

---

## 7. 生产级上下文工程检查清单

在将多轮 Agent 推向生产环境前，建议逐项核验以下工程条目：

- [ ] **L1 字节级不可变**：为每轮请求的 L1（系统指令 + 规范化工具 Schema）计算 `prefix_hash`，告警任何非预期的会话内漂移；确认 L1 中无时间戳、随机 UUID 或动态计数器。
- [ ] **工具表静态化**：会话期间不通过增删 L1 工具 Schema 控制权限，而是通过 Harness 门控或受限解码实施阶段权限约束。
- [ ] **双水位纪元策略**：明确配置高水位 $W_{\mathrm{hi}}$ 与低水位 $W_{\mathrm{lo}}$；验证纪元内采用严格只追加策略，绝不每轮改写早期历史。
- [ ] **关键小观察免掩码**：观察掩码规则同时检查长度阈值与关键字段白名单，避免把承载核心参数的小体积返回值误替换为占位符。
- [ ] **大体积返回落盘与首尾保留**：工具输出超限时保留退出状态、首尾片段与完整文件指针，避免粗暴截尾丢掉最终汇总或截头丢掉根因异常。
- [ ] **压实 Schema 不可损毁反例**：检查点结构中强制包含「硬约束（L2 只读拷贝）」「已修改产物」「已证伪假设及反例」与「剩余待办」。
- [ ] **缓存与窗口可观测指标**：每轮 Trace 记录 `total_input_tokens`、`cached_read_tokens`、`prefix_hit_rate`、`active_context_ratio` 与 `compaction_count`，单独追踪有效推理窗口退化拐点。
- [ ] **记忆版本失效测试**：上线前运行「文档更新 / 委托变更」回归用例，确认历史记忆不会覆盖最新权威事实。

---

## 8. 延伸阅读与配套实验

- **教材核心章节**：
    - [第 28 章 使用预训练语言模型](../part09-language-models/chapter28/README.md)（[28.3 提示与上下文学习](../part09-language-models/chapter28/28-04.md)）
    - [第 39 章 推理服务系统](../part12-compression-inference/chapter39/README.md)（[39.4 前缀缓存与共享前缀工作负载](../part12-compression-inference/chapter39/39-04.md)）
    - [第 41 章 智能体与工具使用](../part13-agents-reasoning/chapter41/README.md)（[41.3 智能体循环与执行框架](../part13-agents-reasoning/chapter41/41-03.md)）
    - [第 42 章 检索、上下文与长期记忆](../part13-agents-reasoning/chapter42/README.md)（[42.6 工作记忆、情景记忆与技能](../part13-agents-reasoning/chapter42/42-12.md) · [42.7 写入、更新、遗忘与记忆评估](../part13-agents-reasoning/chapter42/42-13.md)）
- **关联前沿专题**：
    - [前沿工程专题总览](../frontier-engineering.md)
    - [专题二：Agent Harness、MCP/A2A 协议、Agent Skills 与 Coding/GUI Agent](agent-harness-protocols.md)
    - [专题三：Agentic RL、多轮工具强化学习与在线策略蒸馏](agentic-rl-opd.md)
- **零 GPU 白盒子实战实验**：
    - [白盒子实战实验指南](../labs-guide.md)
    - [`labs/05_context_agent_harness.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/05_context_agent_harness.py)（不可变 L1 前缀哈希校验、观察掩码与窄接口 Trace 自测）
    - [`labs/03_radix_kv_scheduler.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/03_radix_kv_scheduler.py)（RadixAttention 基数树前缀匹配、引用计数与 LRU 驱逐模拟）
