# 专题五：生产级全栈 RAG 架构与评测闭环

> **定位与边界**：本书[第 29 章](../part09-language-models/chapter29/README.md)与[第 42 章](../part13-agents-reasoning/chapter42/README.md)分别从对比嵌入、稀疏/稠密索引和证据核查的角度建立了检索增强生成（RAG）的理论框架。本专题将其推进至**生产级全栈工程架构**，系统拆解从版面解析、父子分块、上下文增强检索（Contextual Retrieval）、BM25 + 双编码器混合召回、RRF 融合、Cross-Encoder / 晚交互重排到有据引文生成的完整链路，并给出五代 RAG 范式权衡矩阵与分层量化评测闭环。本文不虚构任何厂商榜单或实验提升百分比。
>
> - **对应教材章节**：[第 29 章 编码器、嵌入与检索](../part09-language-models/chapter29/README.md) · [第 42 章 检索、上下文与长期记忆](../part13-agents-reasoning/chapter42/README.md) · [第 25 章 预测不确定性与风险决策](../part07-structured-inference/chapter25/README.md) · [第 71 章 视觉语言模型与跨模态对齐](../part17-multimodal/chapter71/README.md)
> - **配套白盒子实验**（详见 [白盒子实战实验指南](../labs-guide.md)）：[`Lab 04`（纯 Python 混合 RAG 流水线：分块 + BM25 + 稠密检索 + RRF + Recall@K / MRR 评测）](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py)

---

## 1. 为什么「向量库 + Top-K」在真实生产中频频失灵？

很多团队搭建的第一个原型只有三行逻辑：把 PDF 抽成纯文本按固定字符数切块、算向量写入向量库、查询时取余弦相似度最高的 Top-5 塞进提示词（即 **Naive RAG**）。一旦接入真实企业手册、财报、法律条文或技术工单，这类原型往往迅速暴露五类结构性失灵：

1. **解析失真**：双栏排版 PDF 被按行横穿拼接、跨页表格丢掉表头、扫描件或公式变成乱码，导致知识在入库第一步就被破坏。
2. **切块断语境**：切出来的片段写着「本条上限调整为 30 天，不适用于例外情形」，却丢掉了它隶属于哪份制度、哪一年生效以及主语是谁。
3. **稠密检索盲区**：双编码器把整段文本压缩进单个向量，擅长捕捉同义语义，却常常对精确型号（如 `ERR-4012`）、法条编号、专有缩写与罕见人名失明。
4. **排序失焦与证据冗余**：Top-5 中可能塞进 4 段表述高度重复的背景介绍，反而把回答问题最关键的一条例外条款挤在了第 12 名。
5. **无约束生成与拒绝失灵**：模型把预训练参数记忆混入检索结果，伪造不存在的引用编号；或者在知识库根本没有答案时依然自信地拼凑结论。

解决上述问题不能靠反复微调一条提示词，而需要把 RAG 建设成一条**离线摄入与在线检索分离、每一层均可独立量化诊断**的全栈流水线：

```mermaid
flowchart TB
    subgraph Offline["离线文档摄入与索引构建流水线"]
        direction LR
        D0["异构源文档：PDF / 表格 / 幻灯片 / Wiki"] --> D1["版面感知解析：阅读序恢复 / 表格结构化 / OCR"]
        D1 --> D2["语义与父子分块：小块索引 + 大块上下文"]
        D2 --> D3["Contextual Retrieval：文档与章节路径上下文增强"]
        D3 --> I1["稀疏倒排索引：BM25 + 领域分词"]
        D3 --> I2["稠密向量索引：Bi-Encoder + HNSW/IVF"]
        D3 --> I3["文档存储与元数据/ACL 权限索引"]
    end

    subgraph Online["在线混合检索、重排与有据生成流水线"]
        direction LR
        Q0["用户查询 + 租户/权限上下文"] --> Q1["查询理解：改写 / 过滤条件下推 / 路由"]
        Q1 --> R1["BM25 稀疏召回 Top-M1"]
        Q1 --> R2["双编码器稠密召回 Top-M2"]
        R1 --> F["RRF 倒数排名融合"]
        R2 --> F
        F --> RR["精排层：Cross-Encoder 或 晚交互 MaxSim"]
        RR --> PK["父块回溯 + 去重 + 词元预算装包"]
        PK --> GEN["有据引文生成 + 拒答校准门控"]
    end

    I1 -.-> R1
    I2 -.-> R2
    I3 -.->|"检索前权限预过滤与父块回溯"| PK
    GEN --> EV["评测与归因闭环：Recall@K / MRR / NDCG / 忠实度 / 引文准确率"]
```

---

## 2. 离线摄入与分块工程：版面解析、父子块与 Contextual Retrieval

检索系统的上限往往在**离线解析与分块阶段**就已经锁定：任何在入库阶段被截断、乱序或丢失来源元数据的事实，在线阶段再强的重排模型也无力回天。

### 2.1 版面感知解析（Layout-Aware Ingestion）与权限前置

面向工程文档的解析器应当保留文档的**逻辑树结构**，而不是输出一团扁平字符串：

- **版面与阅读序恢复**：先通过版面检测区分标题、正文、多栏区域、页眉页脚、脚注、表格与图注；剔除每页重复的页眉页脚（否则会在 BM25 与向量库中制造大量高词频噪声），按真实视觉阅读序拼接多栏正文。
- **表格保真序列化**：严禁把跨行表格切成没有表头的孤立行。若表格较长必须切分，每一子块都应**重复注入表标题与完整列头**，或同时保存结构化 HTML/Markdown 与按行展开的键值对摘要。
- **元数据契约与检索前权限过滤（Pre-Filtering）**：每个分块入库时必须绑定不可变元数据契约：
  - 溯源字段：`doc_id`、`doc_version`、`effective_date`（生效日期）、`section_path`（章节面包屑）、`page_no`、`char_span`。
  - 访问控制字段（ACL）：`tenant_id`、`allowed_roles`。**权限过滤必须下推到稀疏与稠密索引查询内部（Pre-Filtering）**，绝不能先召回全库 Top-K 再在后处理丢弃无权片段——后者不仅存在信息侧漏风险，还会在高选择性权限下导致最终可用候选数骤降为零。

### 2.2 语义分块与父子块检索（Parent–Child / Small-to-Big）

分块大小存在一对天然矛盾：

- **检索希望块越小越好**：单个细粒度片段（例如 150–300 词元）主题单一，向量表示不会被无关句子稀释，BM25 长度归一化也不会被冗余文本拖累。
- **生成希望上下文越完整越好**：大模型要正确判断「该条款是否适用于当前用户」，往往需要同时看到相邻的前提条件、定义段与例外说明（例如 600–1200 词元）。

主流生产架构通过两条互补机制化解这一矛盾：

1. **结构感知与语义边界分块**：优先沿 Markdown/HTML 标题层级与自然段落递归切分，避免在句子、代码块或公式中间硬切；在无显式标题的长文本中，可计算相邻句嵌入余弦相似度，在**语义跃迁谷底**处落刀切分。
2. **父子块索引（Parent–Child Chunking）**：离线把每段完整的**父块（Parent Chunk）**存入文档库，再将其细分为若干带少量重叠的**子块（Child Chunks）**并仅对子块建向量与 BM25 索引（记录 `parent_id`）。在线检索命中高信噪比子块后，按 `parent_id` 回溯取出完整父块（并对命中同一父块的多个子块去重）送入重排或生成阶段。

### 2.3 Contextual Retrieval（上下文增强检索）

即使采用父子块，单个子块在建索引时仍常常是**语境残缺的**。例如财报里的一个子块仅写着：

> 「本季度该分部毛利率环比下降 1.8 个百分点，主要因原材料采购周期错配所致。」

它既没写公司名称，也没写年份季度和具体业务分部。无论是 BM25 还是双编码器，都很难将其与查询「XX 公司 2025 年第三季度工业分部毛利率变动原因」匹配。

**Contextual Retrieval** 的核心做法是在**写入 BM25 倒排索引和计算稠密向量之前**，为每个分块前置一段简短的文档级定位头（Contextual Header）：

- **零额外模型成本的确定性增强（优先落地）**：将文档元数据与标题路径格式化为固定前缀，例如 `[文档：XX公司2025Q3财报 | 版本：2025-10-30 | 章节：分部经营分析 > 工业分部]`，直接拼接在分块文本前一起建双索引。仅此一步通常就能消除大量指代歧义。
- **面向非结构化长文的 LLM 上下文摘要增强**：对缺乏清晰目录的纪要、合同或技术报告，可在离线摄入时借助 Prompt Caching 将整篇文档放入缓存前缀，逐块生成 1–2 句「该片段在整篇文档中的定位说明」并前置到子块头部。由于同一文档的所有分块共享同一份文档前缀 KV，边际离线预处理成本可控；同时务必保留原始未改写正文用于最终引文核对，防止预处理摘要引入事实偏移。

---

## 3. 混合检索、RRF 融合、重排与有据生成

### 3.1 稀疏检索（Okapi BM25）与稠密双编码器的互补机制

现代生产检索几乎都以**稀疏 + 稠密混合召回**取代单一向量库，原因在于二者捕获的信号正交：

1. **稀疏检索（Okapi BM25）**：基于精确词项匹配的倒排索引打分（衔接[第 29.4 节](../part09-language-models/chapter29/29-05.md)）：

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\mathrm{avgdl}}\right)},
\qquad
\mathrm{IDF}(t) = \ln\!\left(\frac{N - n(t) + 0.5}{n(t) + 0.5} + 1\right).
$$

其中 $f(t, d)$ 为词项 $t$ 在文档块 $d$ 中的词频，$|d|$ 为块长，$\mathrm{avgdl}$ 为全库平均块长，$N$ 为总块数，$n(t)$ 为含词项 $t$ 的块数；超参数 $k_1 \in [1.2, 2.0]$ 控制高频词的饱和速度，$b \approx 0.75$ 控制对过长块的惩罚力度。在中文与中英混排工程语料中，分词策略直接左右 BM25 召回上限：应当显式保留错误码、标识符、驼峰/下划线符号与领域词典，并对未登录中文词补充字符二元组（bigram）兜底。

2. **稠密双编码器（Dense Bi-Encoder）**：将查询与分块分别独立映射至同维单位超球面，计算内积或余弦相似度 $s_{\mathrm{dense}}(q, d) = \langle E_q(q), E_d(d) \rangle$，离线构建 HNSW 或 IVF-PQ 近似近邻（ANN）索引以实现亚线性检索。其强项在于跨表述语义召回（例如「显存不够怎么微调」匹配「低资源 QLoRA 4-bit 量化适应」），但受限于单向量容量瓶颈（见[第 29A.7 节](../part09-language-models/chapter29/29-13.md)）与 HNSW 在强过滤条件下的图连通性退化。

### 3.2 倒数排名融合（Reciprocal Rank Fusion, RRF）

拿到稀疏召回列表与稠密召回列表后，为什么不直接把两个分数线性加权 $\alpha s_{\mathrm{bm25}} + (1-\alpha) s_{\mathrm{dense}}$？因为 BM25 分数无上界且随查询长度剧烈波动，而稠密余弦相似度往往挤在 $[0.65, 0.90]$ 的窄带内（各向异性锥形分布），跨语料或换模型后权重 $\alpha$ 极易失调。

**RRF（Reciprocal Rank Fusion）** 直接丢弃异构原始分数的量纲，仅依赖各路检索器给出的名次 $\mathrm{rank}_r(d) \in \{1, 2, \dots\}$ 进行无尺度融合：

$$
\mathrm{RRF}(d;\, \mathcal{R}) = \sum_{r \in \mathcal{R}} \frac{w_r}{k + \mathrm{rank}_r(d)}.
$$

- 常数 $k$（经典默认值 $k = 60$）起到平滑作用：防止某一路排第 1 名以压倒性权重淹没在两路中同时稳定进入前 5 名的共识候选；
- 权重 $w_r$ 默认全为 $1$，在代码检索、法条或工单号密集场景下可适度提高稀疏路权重；
- 任何未出现在某路召回列表中的候选，在该路上的贡献自然计为 $0$。

> **动手验证**：运行 [`labs/04_hybrid_rag_pipeline.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/04_hybrid_rag_pipeline.py)，可在纯 Python 环境下构造同时包含精确术语查询与语义改写查询的小语料，直观看到单路 BM25、单路稠密检索与 RRF 融合在 `Recall@K` 与 `MRR` 上的互补效应。

### 3.3 二阶段精排：Cross-Encoder 与晚交互（Late Interaction）

双路召回加 RRF 融合负责把**可能相关的候选**（例如 $M = 40 \sim 100$ 条）高召回地捞入候选池，但双编码器无法让查询词与文档词在表示层直接交互，极易把「包含相同关键词却否定前提」的段落排在前面。精排层（Reranker，衔接[第 42.4.1 节](../part13-agents-reasoning/chapter42/42-04.md)）承担精细判别：

- **Cross-Encoder（交叉编码器）**：将查询与单个候选直接拼接为 `[CLS] q [SEP] d [SEP]` 送入完整双向 Transformer，让查询的每个词元与段落的每个词元执行跨文本全自注意力，直接捕捉否定词、限定范围与因果修饰关系。其单候选复杂度为 $O((m+n)^2)$，无法全库预计算，但在 $M \le 100$ 的候选池上批量推理延迟可控，往往是整条 RAG 流水线中性价比最高的精度升级组件。
- **晚交互多向量检索（Late Interaction / ColBERT / ColPali）**：分别独立编码查询与文档，但**不池化成单个向量**，而是保留文档所有词元（或视觉图像块）的归一化表示 $V \in \mathbb{R}^{n \times h}$；在线查询时仅执行轻量的 **MaxSim 算子**：

$$
s_{\mathrm{MaxSim}}(q, d) = \sum_{i=1}^{m} \max_{1 \le j \le n} \langle u_i, v_j \rangle.
$$

它在双编码器与交叉编码器之间取得了细粒度折中：文档侧向量可以完全离线预计算，同时在线仍保留词元/图块级的局部精确匹配能力；代价是索引存储体积膨胀（工程上通常以 2-bit/4-bit 残差压缩缓解）。

### 3.4 父块回溯、去重装包与有据引文生成

精排之后，不能盲目把 Top-$K$ 原样拼进提示词，而应经过确定性的**上下文装包与归属契约**（衔接[第 42.4.2 节](../part13-agents-reasoning/chapter42/42-04.md)与[专题一](context-engineering.md)）：

```python
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    version: str
    text: str
    token_len: int


def rrf_fuse(
    ranked_lists: list[list[str]],
    weights: list[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Scale-invariant Reciprocal Rank Fusion over multiple retriever lists."""
    ws = weights if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)
    for rlist, w in zip(ranked_lists, ws):
        for rank, cid in enumerate(rlist, start=1):
            scores[cid] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def pack_parent_context(
    reranked_child_ids: list[tuple[str, float]],
    child_to_parent: dict[str, Chunk],
    token_budget: int,
    min_score: float,
) -> tuple[list[Chunk], bool]:
    """Deduplicate by parent_id under token budget; signal abstention if evidence is weak."""
    selected: list[Chunk] = []
    seen_parents: set[str] = set()
    used_tokens = 0
    for cid, score in reranked_child_ids:
        if score < min_score:
            continue
        parent = child_to_parent[cid]
        if parent.parent_id in seen_parents:
            continue
        if used_tokens + parent.token_len > token_budget:
            continue
        selected.append(parent)
        seen_parents.add(parent.parent_id)
        used_tokens += parent.token_len
    should_abstain = len(selected) == 0
    return selected, should_abstain
```

在生成阶段，通过结构化证据块（显式编号 `[E1] doc_id / version / section`）要求模型遵守三条硬契约：

1. **句级/论断级显式归属**：每个事实性论断必须紧跟对应证据编号（如 `[E2]`），禁止笼统在文末堆砌所有来源编号；
2. **版本冲突显式披露**：当不同生效日期的文档给出矛盾结论时，模型必须引用最新版本并明示旧版差异，而非私自平均或静音覆盖；
3. **证据不足主动拒答（Abstention）**：当重排得分低于校准阈值，或装包证据无法覆盖问题的核心子条件时，明确输出「现有证据不足以回答某项具体问题」并列出缺失的查证项。

---

## 4. 五代 RAG 范式深度权衡矩阵

面对不同业务形态，盲目堆砌复杂架构（例如对简单 FAQ 强上 GraphRAG 或多轮 Agentic RAG）往往只会拉高延迟与维护成本。下表从架构机理、构建/运行代价与边界条件对比五类主流 RAG 范式：

| 范式 | 核心架构机制 | 离线构建与维护成本 | 在线延迟与词元开销 | 最擅长的问题形态 | 典型失效边界与工程风险 |
|---|---|---|---|---|---|
| **Naive RAG** | 固定切块 + 单一稠密向量库 + Top-K 拼接 | 极低（一次嵌入即可） | 最低（1 次向量查询 + 1 次生成） | 结构单一、短文本、纯语义 FAQ 原型 | 专名/编码漏召、跨段断语境、表格公式失真、高幻觉率 |
| **Hybrid + Rerank RAG** | 版面解析 + 父子块/Contextual + BM25 + 稠密 + RRF + Cross-Encoder/晚交互精排 | 中等（维护双索引与版本元数据，增量更新清晰） | 中低（并行召回 + 轻量精排 + 1 次生成） | **80% 以上企业知识库问答、手册查证、客服与代码文档检索** | 需跨数十篇文档做全局主题归纳，或需动态多跳推理补证的问题 |
| **GraphRAG** | 离线用 LLM 抽取实体/关系三元组构建知识图谱，并做层次社区聚类与社区摘要；在线支持局部子图遍历或全局社区 Map-Reduce 归约 | **高**（全量建图消耗大量 LLM Token；文档修订时实体消歧与增量删改图谱复杂） | 中高（局部检索较快；全局归约需多路聚合） | **全局宏观汇总问题**（如「整批 500 份审计报告中共性的主要风险类别」）、多跳实体关系脉络查询 | 实体抽取漏提/同名错并导致图谱噪声；对单一精确数值条款查证往往反而不如 Hybrid RAG 精准且昂贵 |
| **Agentic RAG** | 由智能体循环主导：查询改写/拆解 $\to$ 多工具路由（检索/SQL/代码库）$\to$ 检验当前证据充分性 $\to$ 迭代多跳追查或最优停止（衔接[第 42.5 节](../part13-agents-reasoning/chapter42/42-05.md)与[专题二](agent-harness-protocols.md)） | 中等（复用高质量底座索引，额外投入在工具契约与检索状态机） | **高且方差大**（多轮 LLM 推理 + 多次检索调用，需设最大跳数与词元预算熔断） | 复合多跳问题（先查 A 确定代号，再凭代号查 B 的最新版规程）、跨结构化数据库与文档的混合取证 | 循环失控、错误改写带偏后续检索、多轮观察挤爆上下文导致 Context Rot |
| **Multimodal RAG（含 ColPali 视觉页面检索）** | 跳过脆弱的 OCR 与表格转文本，直接将 PDF/PPT/图纸页面渲染为高分辨率图像；用 VLM 编码为多图块向量并以 **MaxSim 晚交互**直接检索相关页面，再将原图送入 VLM 阅读作答 | 中高（按页视觉编码与多向量存储，免去复杂规则版面解析工程） | 中高（视觉编码 + 多向量检索 + VLM 多图高分辨率推理消耗大量视觉词元） | **扫描件、复杂多栏财报图表、架构流程图、工程蓝图、幻灯片**等「信息藏在版式与视觉元素里」的文档 | 纯长文密集法条/代码检索存储与推理不如纯文本经济；超密集小字号页面受 VLM 输入分辨率限制，常需与文本混合使用 |

> **渐进式选型原则**：任何生产项目都应先以 **Hybrid + Rerank + 父子块/确定性上下文头 + 量化评测集** 作为稳固底座。只有当离线错误归因明确证明瓶颈所在时，才定向叠加进阶组件：
> - 图表/扫描件/复杂版式导致解析失真 $\to$ 叠加 **Multimodal RAG（ColPali 视觉页检索分支）**；
> - 跨文档多跳追查或结合 SQL/API 查证 $\to$ 升级为有界预算的 **Agentic RAG**；
> - 频繁出现面向全语料的全局归纳总结需求 $\to$ 为对应子库增量引入 **GraphRAG**。

---

## 5. 量化评测闭环与分层归因诊断

没有离线基准集和分层指标的 RAG 迭代，本质上是在盲人摸象——改完分块大小或换了重排器后，只能凭几条主观样例「感觉变好了」。生产级 RAG 必须把**检索层评测**与**生成/归属层评测**严格解耦，构建自动化回归流水线。

### 5.1 核心数学指标体系

#### 检索与排序层指标（确定性计算，毫秒级跑完）

设测试查询集为 $Q$。对每条查询 $q \in Q$，标注好的标准证据块集合为 $\mathcal{G}_q$，系统返回的前 $K$ 个候选有序列表为 $\mathcal{R}_q^{(K)} = (d_1, \dots, d_K)$：

1. **Recall@K（召回率）**：衡量标准证据有多少进入了前 $K$ 候选池（重点关注粗排阶段的 `Recall@50` 与送入生成阶段的 `Recall@5`）：

$$
\mathrm{Recall}@K(q) = \frac{\left|\mathcal{G}_q \cap \mathcal{R}_q^{(K)}\right|}{|\mathcal{G}_q|}.
$$

2. **MRR（Mean Reciprocal Rank，平均倒数排名）**：衡量**第一条正确证据**排得有多靠前，记 $\mathrm{rank}_q^*$ 为首个相关证据在返回列表中的位次（未命中记 $\infty$）：

$$
\mathrm{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\mathrm{rank}_q^*}.
$$

3. **NDCG@K（Normalized Discounted Cumulative Gain）**：当不同文档具有**分级相关性** $y_i \in \{0, 1, 2, 3\}$（如 0=无关、1=背景补充、2=部分证据、3=核心决定性证据）时，对靠后位置施加对数折损，并与理想排序 $\mathrm{IDCG}@K$ 归一化：

$$
\mathrm{DCG}@K = \sum_{i=1}^{K} \frac{2^{y_i} - 1}{\log_2(i + 1)}, \qquad
\mathrm{NDCG}@K = \frac{\mathrm{DCG}@K}{\mathrm{IDCG}@K}.
$$

#### 生成、引文归属与拒答校准层指标

设针对查询 $q$，送入生成器的上下文证据集合为 $C$，模型生成的回答经原子化拆解得到 $m$ 条独立事实论断 $\{c_1, \dots, c_m\}$，每条论断附带的引用集合记为 $S_j \subseteq C$：

4. **忠实度（Faithfulness / 证据蕴含率）**：衡量生成回答中有多大比例的事实论断**严格被给定上下文 $C$ 逻辑蕴含**（而不是来自模型脑补或参数记忆）：

$$
\mathrm{Faithfulness} = \frac{1}{m} \sum_{j=1}^{m} \mathbb{I}\!\left[C \models c_j\right].
$$

5. **引文精确率与引文召回率（Citation Precision & Citation Recall）**：
   - **引文召回率（Citation Recall）**：需要证据支撑的论断中，其附带引用集合 $S_j$ 确实能充分推出 $c_j$ 的比例；
   - **引文精确率（Citation Precision）**：在所有标注出来的 `(论断, 引用)` 对中，该条引用确实对对应论断起到必要支撑作用的比例（防止模型为了刷高召回率而在每句话后面无脑贴满 `[E1][E2][E3][E4]`）：

$$
\mathrm{CitRec} = \frac{1}{m} \sum_{j=1}^{m} \mathbb{I}\!\left[S_j \neq \emptyset \;\land\; S_j \models c_j\right],
\qquad
\mathrm{CitPrec} = \frac{\sum_{j=1}^{m} \sum_{e \in S_j} \mathbb{I}\!\left[e \text{ 对 } c_j \text{ 具有必要支撑}\right]}{\sum_{j=1}^{m} |S_j|}.
$$

6. **拒答校准（Abstention Calibration）**：评测集必须包含显式构造的**不可回答切片**（知识库完全缺失、权限隔离不可见、仅有已作废旧版文档），借鉴[第 25.7 节](../part07-structured-inference/chapter25/25-07.md)的选择性预测思想，分别追踪：
   - **不可答误答率（Hallucinated Answer Rate）**：应当拒答却强行作答的比例；
   - **可答误拒率（False Refusal Rate）**：证据充足却保守拒答的比例；
   - 联合绘制风险–覆盖率曲线（Risk–Coverage Curve），据此标定重排得分门槛与提示词保守度。

> **评测防循环原则**：用强模型当裁判（LLM-as-a-Judge）自动计算忠实度与引文准确率时，**必须定期在人工精标金标准子集（Golden Slice）上校验裁判与人工标注的一致率（如 Cohen's $\kappa$）**；同时避免直接用同一个提示词模板既合成评测问题又生成答案，防止测试集陷入表面字面重叠的「自嗨高分」。

### 5.2 分层错误归因矩阵

当端到端答案错误时，按以下漏斗顺序逐层定位，避免「检索没召回却拼命改生成提示词」的无效劳动：

| 诊断层级 | 观测到的量化信号 | 真实根因判定 | 定向修复动作 |
|---|---|---|---|
| **L1 解析与分块层** | 人工直接搜全文，发现目标数值/表格在入库文本中已乱码、截断或丢失表头 | 离线摄入链路破坏原始信息 | 升级版面解析器、表格保真序列化或引入视觉页面索引分支 |
| **L2 粗排召回层** | 标准证据未进入融合候选池（`Recall@50 = 0`） | 语义/词汇失配、块上下文残缺、分词漏词或 ACL 预过滤导致图断连 | 补强 BM25 领域分词、为分块加 Contextual Header、做查询改写或扩充召回路 |
| **L3 精排与装包层** | `Recall@50 > 0`，但重排/装包后 `Recall@K_ctx = 0` | 重排模型领域失配、重复子块挤占上下文预算、父块过长被截断 | 换用或微调 Cross-Encoder/晚交互精排器、按 `parent_id` 去重装包、调整预算分配 |
| **L4 生成与归属层** | 标准证据已在最终上下文 $C$ 内，但回答错误、漏条件或引用张冠李戴 | 上下文过长引发 Lost-in-the-Middle、模型忽略版本日期、过度依赖参数记忆 | 压缩无关冗余块、显式结构化标注 `[E_i]` 与生效日期、强化引用约束与温度压低 |
| **L5 拒答门控层** | 可答切片正常，但在不可答切片上频繁编造答案 | 缺少重排分数阈值门控或系统提示未明确鼓励拒答 | 引入校准后的分数门槛 + 明确拒答输出协议，并在回归集锁定不可答切片门槛 |

---

## 6. 常见生产失效模式与上线核查清单

### 6.1 典型失效模式汇总

| 失效模式 | 真实场景表现 | 工程根因 | 防御手段 |
|---|---|---|---|
| **多版本幽灵召回** | 新版规程已上线，但用户问旧关键词时系统仍引用三年前已废止条款 | 增量入库只追加新版本，未下线或降权旧版本文档，且索引元数据未强制过滤 `status=active` | 文档生命周期状态机（写入新版本同步标记旧版 `deprecated`）+ 生效日期元数据显式展示 |
| **后置权限过滤引发信息泄漏或空召回** | 先全局向量搜 Top-20 再过滤用户角色，导致低权限用户看不到任何有效结果，或缓存复用泄露他组摘要 | 权限校验放在 ANN 检索之后，而非索引内部预过滤 | ACL 租户/角色标签下推至向量库/BM25 原生 Pre-Filter，严禁跨权限共享最终答案缓存 |
| **合成评测集过拟合** | 离线基准分极高，上线真实用户提问却大批答非所问 | 评测问题完全由 LLM 照着单个切块照抄原句生成，天然偏爱原切块粒度与字面匹配 | 收集脱敏真实用户日志、构造跨段多条件与模糊口语问题，并纳入不可答对抗样本 |
| **父块膨胀引发注意力稀释** | 把每个命中子块都回溯为 2000 词元整节塞进提示，上下文迅速堆到上万词元反而答漏细节 | 忽略了总词元预算与去重，把大量无关邻接段落一起喂给生成器 | 对父块设合理上限（如 500–1000 词元）、按 `parent_id` 合并去重，并对装包后的总上下文做上限控制 |

### 6.2 生产级 RAG 上线核查清单

- [ ] **离线保真抽检**：针对 PDF 多栏、复杂合并单元格表格、公式与扫描件四类难样本做人工抽检，确认入库分块无阅读序错乱、无断头表格。
- [ ] **元数据与权限强校验**：自动化单测验证无权限租户在任意查询下绝不会从 BM25、向量库或缓存中召回越权片段；版本更新具备幂等删除/替换能力。
- [ ] **双路召回 + RRF + 精排基线**：在真实代表性评测集上分别记录单路 BM25、单路稠密、RRF 融合与加精排后的 `Recall@5 / Recall@20 / MRR / NDCG@10`，确认每一层都带来可量化正向收益再上线。
- [ ] **有据引文与拒答切片通关**：评测集覆盖至少三类切片——单段精确查证、跨段/带限定条件问答、不可答/已过期切片——同时追踪忠实度、引文精确率/召回率与误答率。
- [ ] **在线全链路 Trace 观测**：每次线上请求记录查询改写结果、粗排/精排候选 ID 与得分、实际装包词元数、是否触发拒答以及用户反馈，定期把线上 Bad Case 沉淀进离线回归集。

---

[上一专题：专题四 现代推理引擎架构与低门槛微调部署](inference-and-finetuning.md) · [返回前沿工程专题总览](../frontier-engineering.md) · [下一专题：专题六 具身智能与世界模型工程工具链](embodied-vla-toolchain.md) · [白盒子实战实验指南](../labs-guide.md)
