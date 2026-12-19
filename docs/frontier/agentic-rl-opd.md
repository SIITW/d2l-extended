# 专题三：Agentic RL、多轮工具强化学习与在线策略蒸馏

> **专题导读**：本专题衔接 [前沿工程专题总览](../frontier-engineering.md)，聚焦后训练（Post-Training）从经典 RLHF 走向 **RLVR（可验证奖励强化学习）**、**多轮工具交织 Agentic RL** 与 **在线策略蒸馏（OPD / OPSD）** 的核心数学机制与工程防线。文中所有推导与数值示例均为精确解析算例，不虚构任何 GPU 训练曲线或榜单实测分数。
>
> **教材回查**：[第 35 章 偏好优化与强化学习](../part11-preference-verification/chapter35/README.md) · [第 36 章 蒸馏与推理](../part11-preference-verification/chapter36/README.md) · [第 41 章 智能体与工具使用](../part13-agents-reasoning/chapter41/README.md) · [第 44 章 智能体的搜索与自改进](../part13-agents-reasoning/chapter44/README.md)
>
> **白盒子实验**：[白盒子实战实验指南](../labs-guide.md) · [`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py) · [`labs/07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py)

---

## 1. 后训练范式演进与选型决策

大语言模型后训练正在沿两个正交维度快速演进：

1. **反馈信号来源**：从依赖人类偏好拟合的标量奖励模型（Reward Model），演进到数学/代码/执行环境提供的**确定性可验证奖励（RLVR）**，再进一步演进到由强教师或特权上下文自身分支在学生实际轨迹上给出的**稠密词元级对数概率监督（OPD / OPSD）**；
2. **采样轨迹形态**：从单轮纯文本回复，演进到长思维链（Long CoT），再到与搜索引擎、代码沙盒及外部工具交织的**多轮智能体轨迹（Agentic Rollout）**。

不同任务条件对应的算法选型路径可概括如下：

```mermaid
flowchart TD
    S["后训练任务需求与监督信号盘点"] --> Q1{"是否存在更强教师模型<br/>或可提供特权参考解?"}
    Q1 -->|"是：需高样本效率与稠密信用分配"| OPD["在线策略蒸馏<br/>OPD / OPSD<br/>(学生采样 + 教师逆向 KL)"]
    Q1 -->|"否：需自主探索超越示范"| Q2{"任务是否有确定性<br/>可验证结果 / 沙盒?"}
    Q2 -->|"否：开放偏好/风格对齐"| PPO["PPO / DPO 家族<br/>(奖励模型或偏好对)"]
    Q2 -->|"是：RLVR / Agentic RL"| Q3{"是否含多轮外部工具<br/>与环境观察?"}
    Q3 -->|"单轮长推理"| Q4{"是否为 MoE 或极长 CoT<br/>存在词元比率高方差?"}
    Q4 -->|"否：稠密模型默认基线"| DAPO["GRPO → DAPO / CISPO<br/>(Clip-Higher + 动态采样 + 词元级损失)"]
    Q4 -->|"是：MoE / 超长序列"| GSPO["GSPO<br/>(序列级几何平均重要性比率与裁剪)"]
    Q3 -->|"是：Search-R1 / ReTool / ToolRL"| AG["多轮工具交织 RL<br/>(严格观察 Loss Mask=0 +<br/>DAPO/GSPO/CISPO + 防作弊验证器)"]
```

---

## 2. 策略优化目标家族完整数学对照：PPO / GRPO / DAPO / GSPO / CISPO

为便于横向对比，统一采用与 [第 35 章](../part11-preference-verification/chapter35/README.md) 兼容的记号：给定提示分布 $x \sim \mathcal{D}$，由旧行为策略 $\pi_{\mathrm{old}}$ 对同一提示独立采样一组 $G$ 条轨迹 $\{y_i\}_{i=1}^{G}$，第 $i$ 条轨迹长度为 $T_i = |y_i|$，验证器或环境给出的轨迹奖励为 $r_i = r(x, y_i)$。定义第 $i$ 条轨迹第 $t$ 个词元的**词元级重要性采样比率（Token-Level Importance Ratio）**：

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t} \mid x, y_{i,<t})}.
$$

### 2.1 PPO（近端策略优化）

经典 RLHF 采用带独立价值网络（Critic）$V_\phi$ 的 PPO（详见 [第 35.2 节](../part11-preference-verification/chapter35/35-02.md)）。利用广义优势估计（GAE）为每个词元位置估计优势 $\hat{A}_{i,t}^{\mathrm{GAE}}$，并最大化对称裁剪代理目标：

$$
\mathcal{J}_{\mathrm{PPO}}(\theta) = \mathbb{E}\!\left[\min\!\left(\rho_{i,t}(\theta)\,\hat{A}_{i,t}^{\mathrm{GAE}},\;\operatorname{clip}\!\left(\rho_{i,t}(\theta),\, 1-\varepsilon,\, 1+\varepsilon\right)\hat{A}_{i,t}^{\mathrm{GAE}}\right)\right].
$$

- **优势**：理论成熟，能在长轨迹中提供逐步价值基线以降低方差；
- **在大模型 RLVR 中的瓶颈**：必须额外训练并常驻一套与 Actor 同量级的 Critic 参数与优化器状态（显存与通信开销几乎翻倍）；且在仅存在稀疏终局二值奖励的长思维链上，Critic 本身难以在训练初期拟合准确价值，容易产生有偏基线。

### 2.2 GRPO（组相对策略优化）

GRPO 彻底移除 Critic 网络，转而对同一提示 $x$ 采样的 $G$ 条轨迹做组内标准化，得到整条轨迹共享的相对优势（详见 [第 35.4.2 节](../part11-preference-verification/chapter35/35-04.md)）：

$$
\mu_G = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_G)^2}, \qquad \hat{A}_i = \frac{r_i - \mu_G}{\sigma_G + \delta}.
$$

其经典样本级平均目标（含对参考策略 $\pi_{\mathrm{ref}}$ 的 KL 惩罚项 $\mathbb{D}_{\mathrm{KL}}$，工程上常用非负低方差的 Schulman $k_3$ 估计子）写作：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x,\; \{y_i\} \sim \pi_{\mathrm{old}}}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}\left(\min\!\left(\rho_{i,t}\hat{A}_i,\;\operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta\,\mathbb{D}_{\mathrm{KL}}\!\left(\pi_\theta \Vert \pi_{\mathrm{ref}}\right)\right)\right].
$$

尽管 GRPO 成为 RLVR 的标准基线，大规模长思维链训练暴露出它的**四类结构性病灶**：

1. **熵坍缩（Entropy Collapse）**：对称裁剪 $1+\varepsilon$ 强烈压制低概率探索词元的概率增长，策略迅速收敛为单一僵化模板；
2. **零梯度浪费**：随着模型变强或面对过难题，越来越多组出现「全对（$r_i \equiv 1$）」或「全错（$r_i \equiv 0$）」，导致 $\hat{A}_i \equiv 0$，空耗前反向计算并缩小有效批量；
3. **长度偏差（Length Bias）**：式中的 $\frac{1}{T_i}$ 先对每条样本内部平均再跨样本平均（即 [第 35.4.3 节](../part11-preference-verification/chapter35/35-04.md) 式 35.12 的 $J_{\mathrm{sample}}$）。这导致：**较短的正确回答**单个词元获得更大正梯度，而**冗长胡言乱语的错误回答**单个词元的负惩罚被 $\frac{1}{T_i}$ 稀释，诱发错误轨迹越来越长；
4. **截断噪声**：触及最大长度 $L_{\max}$ 被硬截断的合理推理轨迹被粗暴判为 $r = 0$，向正确的中间推理步骤灌入强负梯度。

### 2.3 DAPO（解耦裁剪与动态采样策略优化）

DAPO 针对上述四项病灶给出了四个可解耦验证的工程与数学改进，其目标函数（常在纯推理 RLVR 中令 $\beta = 0$ 以释放探索空间）为：

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta) = \mathbb{E}_{x,\; \{y_i\} \sim \pi_{\mathrm{old}}}\!\left[\frac{1}{\sum_{i=1}^{G} T_i}\sum_{i=1}^{G}\sum_{t=1}^{T_i}\min\!\left(\rho_{i,t}\hat{A}_i,\;\operatorname{clip}\!\left(\rho_{i,t},\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\right)\right],
$$

并附带采样过滤约束 $0 < \big|\{i : r(x, y_i) = 1\}\big| < G$。四个核心机制逐项拆解如下：

1. **Clip-Higher（非对称放宽上界，$\varepsilon_{\mathrm{low}} < \varepsilon_{\mathrm{high}}$，如 $0.20$ vs $0.28$）**
   考察两个正优势词元：高概率常规词元 $\pi_{\mathrm{old}} = 0.80$ 与低概率关键探索词元（如转折反思词）$\pi_{\mathrm{old}} = 0.01$。在对称裁剪 $\varepsilon = 0.2$ 下，单步内高概率词元可被推高到 $0.80 \times 1.2 = 0.96$（几乎锁死分布），而低概率好词元最多只升到 $0.01 \times 1.2 = 0.012$，几乎无法翻身，从而加速熵坍缩。将上界放宽至 $1 + \varepsilon_{\mathrm{high}}$ 允许低概率有益探索词元获得更大提升空间，同时保持下界 $1 - \varepsilon_{\mathrm{low}}$ 紧致以防负优势一步把概率打穿到零（参见 [`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py) 的解析验证）。
2. **Dynamic Sampling（动态过采样过滤）**
   在构造更新批次时持续采样并丢弃所有全对或全错的零方差提示组，确保进入梯度的每个提示组都满足 $0 < \sum_i r_i < G$，从而维持稳定的有效梯度信噪比与批量规模。
3. **Token-Level Policy Gradient Loss（词元级全局归一化）**
   将 GRPO 的 $\frac{1}{G}\sum_i \frac{1}{T_i}\sum_t$ 替换为 $\frac{1}{\sum_i T_i}\sum_i \sum_t$（对应 [第 35.4.3 节](../part11-preference-verification/chapter35/35-04.md) 的 $J_{\mathrm{token}}$；同类消除偏差思路也见于 Dr. GRPO 去除 $\frac{1}{T_i}$ 与 $\sigma_G$ 缩放的变体）。每生成的一个词元无论出自长轨迹还是短轨迹都拥有相等梯度权重，从而有效抑制低质量冗长回答。
4. **Overlong Reward Shaping（过长软惩罚整形）**
    设定最大生成长度 $L_{\max}$ 与缓冲区间宽度 $L_{\mathrm{cache}}$，对逼近截断线的轨迹施加连续分段线性长度塑形奖励：

    $$
    R_{\mathrm{length}}(y) =
    \begin{cases}
    0, & |y| \le L_{\max} - L_{\mathrm{cache}}, \\[4pt]
    -\dfrac{|y| - (L_{\max} - L_{\mathrm{cache}})}{L_{\mathrm{cache}}}, & L_{\max} - L_{\mathrm{cache}} < |y| \le L_{\max}, \\[6pt]
    -1, & |y| > L_{\max}.
    \end{cases}
    $$

    或者对未完成硬截断轨迹直接做 Loss Mask 屏蔽，从而大幅降低截断带来的虚假负信号噪声，并平滑引导模型在预算内收束作答。

### 2.4 GSPO（组序列策略优化）：面向长 CoT 与 MoE 的序列级对齐

PPO、GRPO 与 DAPO 虽然把奖励定义在**整条序列**上（$\hat{A}_i$ 与位置 $t$ 无关），却把重要性采样比率 $\rho_{i,t}(\theta)$ 和裁剪定义在**单个词元**上。这种「**序列级奖励 vs 词元级重要性加权**」的粒度错配在两类前沿场景下尤为致命：

- **超长思维链（Long CoT）**：单条轨迹长达数千至上万词元，个别词元的比率噪声经裁剪门控放大后累积，导致整体更新方向剧烈抖动；
- **混合专家架构（MoE）**：参数微调会导致少量词元的离散 Top-$k$ 专家路由发生跳变（Routing Replay 失配），使这些词元的单步 $\rho_{i,t}$ 剧烈飙升或骤降，在传统词元级裁剪下极易引发训练崩溃。

**GSPO（Group Sequence Policy Optimization）** 从重要性采样的第一性原理出发，将比率与裁剪整体提升至**序列级**。为避免原始序列似然比 $\prod_{t=1}^{|y_i|} \rho_{i,t}$ 随长度指数爆炸或下溢，GSPO 定义**长度归一化的序列级重要性比率（几何平均）**：

$$
s_i(\theta) = \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\mathrm{old}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}} = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t} \mid x, y_{i,<t})}\right).
$$

基于 $s_i(\theta)$，GSPO 的裁剪代理目标为：

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta) = \mathbb{E}_{x,\; \{y_i\} \sim \pi_{\mathrm{old}}}\!\left[\frac{1}{G}\sum_{i=1}^{G}\min\!\left(s_i(\theta)\,\hat{A}_i,\;\operatorname{clip}\!\left(s_i(\theta),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\right)\right].
$$

对未触发裁剪的序列直接求导，可以清楚看见 GSPO 与 GRPO 梯度的结构差异：

$$
\nabla_\theta\!\left(s_i(\theta)\hat{A}_i\right) = \underbrace{s_i(\theta)}_{\text{整条序列统一权重}} \hat{A}_i \cdot \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \nabla_\theta \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}).
$$

- 在 GRPO / DAPO 中，同一条轨迹内不同词元乘以各自剧烈波动的 $\rho_{i,t}$，且可能一半词元被裁掉、另一半没被裁掉；
- 在 GSPO 中，整条序列的词元共享同一个平滑的几何平均权重 $s_i(\theta)$，裁剪决策也以整条序列为单位一致生效，从根源上消除了单点 MoE 路由抖动导致的词元级比率尖刺。

> **超参直觉提醒**：因为 $s_i(\theta)$ 是数千个对数比率的算术平均之指数，其波动幅度远小于单个词元的 $\rho_{i,t}$。因此 GSPO 所用的裁剪阈值 $\varepsilon_{\mathrm{low}}, \varepsilon_{\mathrm{high}}$ 通常比词元级方法小一个数量级（典型量级在 $10^{-4}$–$10^{-3}$ 而非 $0.2$），不可直接沿用 PPO 的 $0.2$。

### 2.5 CISPO（裁剪重要性采样权重策略优化）

仔细审视 PPO / GRPO / DAPO 中的 $\min(\rho_{i,t}\hat{A}_i, \operatorname{clip}(\rho_{i,t})\hat{A}_i)$ 项，会发现另一个隐蔽缺陷：**硬梯度归零（Gradient Dropping）**。

当某条正向轨迹（$\hat{A}_i > 0$）中包含极其宝贵的低概率反思拐点词元（例如「等等，先核验边界条件…」），在多次 mini-batch 离策略更新中，只要该词元的概率快速上升导致 $\rho_{i,t} > 1 + \varepsilon_{\mathrm{high}}$，$\min$ 运算符就选中常数项 $(1+\varepsilon_{\mathrm{high}})\hat{A}_i$，使其梯度**瞬间归零**。这意味着最能驱动推理涌现的关键探索词元，反而在裁剪后被整批丢弃。

**CISPO（Clipped Importance Sampling Weight Policy Optimization）** 的核心改动极为简洁：不再对代理目标取 $\min$，而是直接对重要性采样权重执行**裁剪加停止梯度（Stop-Gradient, $\operatorname{sg}$）**，将其作为纯标量系数乘在标准对数似然梯度上：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}_{x,\; \{y_i\} \sim \pi_{\mathrm{old}}}\!\left[\frac{1}{\sum_{i=1}^{G} T_i}\sum_{i=1}^{G}\sum_{t=1}^{T_i} \operatorname{sg}\!\left(\operatorname{clip}\!\left(\rho_{i,t}(\theta),\, 1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\, 1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\right)\right) \hat{A}_{i,t} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\right].
$$

其梯度形式为：

$$
\nabla_\theta \mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{\sum_i T_i}\sum_{i,t} \hat{w}_{i,t}\,\hat{A}_{i,t}\,\nabla_\theta \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\right], \qquad \hat{w}_{i,t} = \operatorname{clip}\!\left(\rho_{i,t},\, 1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\, 1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\right).
$$

如此一来，**所有词元始终保留有界且非零的得分函数梯度**：既靠 $\hat{w}_{i,t}$ 的上下界锁住了离策略重要性权重的方差爆炸，又避免了 PPO 风格 $\min$-裁剪直接把高价值反思词元的梯度一刀切死。

### 2.6 五种策略优化算法综合对照表

| 算法 | 是否需要 Critic | 优势估计粒度 | 重要性比率粒度 | 裁剪机制与超界梯度 | 长度归一化方式 | 典型适用场景与核心权衡 |
|---|---|---|---|---|---|---|
| **PPO** | 需要（独立 $V_\phi$） | 词元级 GAE $\hat{A}_{i,t}$ | 词元级 $\rho_{i,t}$ | $\min$-裁剪；超界梯度为 $0$ | 词元/步均值 | 通用 RLHF；显存重、长程稀疏奖励下 Critic 难学 |
| **GRPO** | 否（组内标准化） | 序列级组相对 $\hat{A}_i$ | 词元级 $\rho_{i,t}$ | 对称 $\min$-裁剪；超界梯度为 $0$ | 样本内均值 $\frac{1}{G}\sum_i \frac{1}{T_i}$ | RLVR 经典基线；易受熵坍缩、零方差组与长度偏差困扰 |
| **DAPO** | 否（组内 + 动态采样） | 序列级 $\hat{A}_i$（过滤零方差） | 词元级 $\rho_{i,t}$ | 非对称 **Clip-Higher**；超界梯度为 $0$ | 全局词元均值 $\frac{1}{\sum T_i}$ | 长思维链稠密模型 RLVR 首选工程配方；需承担过采样吞吐开销 |
| **GSPO** | 否（组内标准化） | 序列级 $\hat{A}_i$ | **序列级几何平均 $s_i(\theta)$** | 序列级 $\min$-裁剪；序列一致生效 | 序列级（可配合词元变体） | **MoE 模型与超长 CoT** 稳定性显著更优；$\varepsilon$ 量级须显著调小 |
| **CISPO** | 否（组内或通用） | 序列级 / 词元级 $\hat{A}_{i,t}$ | 词元级 $\rho_{i,t}$ | **Stop-Grad 权重裁剪**；超界仍保留有界非零梯度 | 全局词元均值 $\frac{1}{\sum T_i}$ | 强调保留低概率反思拐点词元与高离策略复用率；需仔细校准上界防止过冲 |

---

## 3. 在线策略蒸馏（OPD / OPSD）：从稀疏终局奖励到稠密信用分配

### 3.1 离线 SFT 与稀疏 RLVR 的双重天花板

在把推理或工具能力迁移给更小、更快的模型时，两条传统路线各自存在清晰的理论上限：

1. **离线监督微调 / 序列级蒸馏（Off-Policy SFT）的暴露偏差（Exposure Bias）**：学生只在教师写好的完美示范前缀上做最大似然，从未见过自己犯错后的中间前缀。沿用 [第 36.2.4 节](../part11-preference-verification/chapter36/36-02.md) 的误差累积界：若学生每步首次偏离专家路径的概率上限为 $\epsilon$，且首次偏离后余下步骤全部失分，长度为 $T$ 的序列累积期望损失可达 $O(\epsilon T^2)$（二次方恶化）；
2. **稀疏终局 RLVR 的信息带宽瓶颈**：无论一条轨迹是 200 词元还是 8,000 词元，二值终局验证器 $R \in \{0, 1\}$ 整条轨迹最多只提供 **$1$ 比特**反馈信息。假设轨迹在第 $3{,}500$ 个词元处出现一次符号写反，前面 $3{,}499$ 个完全正确的推理词元会被整条轨迹的负优势 $\hat{A}_i < 0$ 一并惩罚——这就是长程**信用分配稀释（Credit Assignment Dilution）**。

### 3.2 在线策略蒸馏（OPD）的数学推导与散度几何

**在线策略蒸馏（On-Policy Distillation, OPD）** 同时打通了「同策略状态覆盖」与「词元级稠密监督」：先由**当前学生策略** $Q_\theta$ 亲自采样轨迹 $y \sim Q_\theta(\cdot \mid x)$，再让冻结的更强教师模型 $P_{\mathrm{T}}$ 在学生实际访问的每一个前缀 $(x, y_{<t})$ 上并行打分，最小化**逆向 KL 散度（Reverse KL）** $D_{\mathrm{KL}}(Q_\theta \Vert P_{\mathrm{T}})$（详见 [第 36.2.2 节](../part11-preference-verification/chapter36/36-02.md)）：

$$
\mathcal{J}_{\mathrm{OPD}}(\theta) = -D_{\mathrm{KL}}\!\left(Q_\theta(\cdot \mid x) \,\Vert\, P_{\mathrm{T}}(\cdot \mid x)\right) = \mathbb{E}_{y \sim Q_\theta}\!\left[\sum_{t=1}^{|y|} r_t^{\mathrm{OPD}}\right],
$$

其中第 $t$ 步的**稠密逐词元即时奖励（Dense Token Reward）**定义为师生对数概率差：

$$
r_t^{\mathrm{OPD}} = \log P_{\mathrm{T}}(y_t \mid x, y_{<t}) - \log Q_\theta(y_t \mid x, y_{<t}).
$$

由策略梯度定理与得分函数零期望性质（$\mathbb{E}[\nabla_\theta \log Q_\theta(y_t \mid h_t) \mid h_t] = 0$），完整序列逆向 KL 的精确无偏梯度包含从当前位置到结尾的**未来累积回报 $G_t$**（对应 [第 36.2.2 节](../part11-preference-verification/chapter36/36-02.md) 式 36.4）：

$$
\nabla_\theta \mathcal{J}_{\mathrm{OPD}}(\theta) = \mathbb{E}_{y \sim Q_\theta}\!\left[\sum_{t=1}^{|y|} G_t\,\nabla_\theta \log Q_\theta(y_t \mid x, y_{<t})\right], \qquad G_t = \sum_{u=t}^{|y|} r_u^{\mathrm{OPD}}.
$$

工程实现中也有两类常见近似：一类保留完整未来回报 $G_t$（或带折扣/基线方差缩减）作为带强化学习框架的逐步优势；另一类（如 GKD 局部散度）在固定学生前缀上仅最小化单步局部散度 $D_{\mathrm{KL}}(q_t \Vert p_t)$。如 [第 36.2.3 节](../part11-preference-verification/chapter36/36-02.md) 所示，局部目标省去了高方差的跨步回报估计，但忽略了早先词元如何改变后续前缀访问概率这一项。

**为什么 OPD 偏好逆向 KL 而非正向 KL？**

- **正向 KL** $D_{\mathrm{KL}}(P_{\mathrm{T}} \Vert Q_\theta)$ 具有**覆峰性（Mode-Covering）**：凡是教师赋予正概率的写法，学生都必须分配概率，否则惩罚发散。小容量学生被迫把概率摊平在多个推理路径之间，容易在中间态生成模糊幻觉；
- **逆向 KL** $D_{\mathrm{KL}}(Q_\theta \Vert P_{\mathrm{T}})$ 具有**寻峰性（Mode-Seeking）**：只要学生在某些词元上给出了教师认为极不可能的高概率（$Q_\theta(y_t) \gg P_{\mathrm{T}}(y_t)$），$r_t^{\mathrm{OPD}} = \log(P_{\mathrm{T}}/Q_\theta) \ll 0$ 就会精准重罚该位置，迫使学生把有限容量集中在教师高置信度的正确推理主干上。

### 3.3 解析算例：稀疏终局奖励 vs OPD 稠密信用分配

考察一条含 $4$ 个决策步的学生轨迹 $y = (y_1, y_2, y_3, y_4)$：前两步推导完全正确，第 $3$ 步犯下关键算术错误，第 $4$ 步据此输出错误答案。设师生在四步对学生实际所选词元的条件概率分别为：

| 位置 $t$ | 语义状态 | 学生概率 $q_t$ | 教师概率 $p_t$ | 稀疏终局 RLVR 信号 $\hat{A}^{\mathrm{bin}}$ | OPD 即时信号 $r_t^{\mathrm{OPD}} = \ln(p_t/q_t)$ | OPD 未来累积 $G_t = \sum_{u \ge t} r_u^{\mathrm{OPD}}$ |
|---:|---|---:|---:|---:|---:|---:|
| $1$ | 正确列式 | $0.80$ | $0.82$ | $-1.00$（误伤） | $+0.025$ | $-2.407$ |
| $2$ | 正确化简 | $0.75$ | $0.78$ | $-1.00$（误伤） | $+0.039$ | $-2.432$ |
| $3$ | **关键算错** | $0.60$ | $0.05$ | $-1.00$（与前同权） | **$-2.485$（精准重罚）** | $-2.471$ |
| $4$ | 顺错写答 | $0.70$ | $0.71$ | $-1.00$（误伤） | $+0.014$ | $+0.014$ |

对比立判：二值终局奖励只能把 $-1.00$ 平均广播到全部 4 个位置，无法区分错在哪一步；而 OPD 的即时对数比 $r_t^{\mathrm{OPD}}$ 几乎只在真正犯错的第 3 步打出 $-2.485$ 的尖峰负反馈，在正确步骤 $t=1, 2$ 上给出接近零的微正信号。这也正是 [`labs/07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py) 所验证的核心不变量。

### 3.4 在线自蒸馏（OPSD / 特权上下文自蒸馏）

如果没有外部更强的教师模型，能否同样享受 OPD 的稠密词元监督？**在线自蒸馏（On-Policy Self-Distillation, OPSD）** 给出了肯定回答（参见 [第 36.2.4 节](../part11-preference-verification/chapter36/36-02.md)）：将**同一模型**拆分为共享架构但输入不同的两条前向支路：

- **学生支路（无特权输入）**：仅读取原始题目 $x$，自回归采样轨迹 $y \sim \pi_\theta(\cdot \mid x)$；
- **教师支路（特权上下文 + Stop-Gradient）**：使用冻结或指数滑动平均权重 $\bar{\theta}$，额外读取已核验的参考解法、单元测试诊断或环境真值提示 $c_{\mathrm{priv}}$，在学生刚写出的前缀 $(x, y_{<t})$ 上并行计算特权条件分布 $\pi_{\bar{\theta}}(\cdot \mid x, c_{\mathrm{priv}}, y_{<t})$，并输出稠密奖励：

$$
r_t^{\mathrm{OPSD}} = \log \pi_{\bar{\theta}}(y_t \mid x, c_{\mathrm{priv}}, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t}).
$$

**OPSD 的两项关键工程护栏**：

1. **防特权信息泄露**：严格审计学生支路的提示构造与 KV 缓存隔离，确保 $c_{\mathrm{priv}}$ 绝不进入学生前缀或共享缓存页；
2. **防死记答案数字**：如果教师仅因看到了最终数字而在答案最后几个词元上给出强尖峰，损失下降并不代表推理泛化。评测时必须更换题目中的数字与变量名，验证学生脱离 $c_{\mathrm{priv}}$ 后的独立解题率确实提升。

### 3.5 计算量对比与范式对照表

沿用 [第 36.2.4 节](../part11-preference-verification/chapter36/36-02.md) 的一阶算力估算：设学生与教师的非嵌入参数量分别为 $N_s, N_t$，生成长度均为 $L$。

- **OPD** 每题由学生采样 $1$ 条轨迹、教师并行前向打分 $1$ 次，采样与打分总计算量约为 $2 L (N_s + N_t)$ FLOP，且教师打分属于高算术强度的**并行预填充（Compute-Bound Prefill）**；
- **$G$ 样本 GRPO** 每题需由学生顺序解码 $G$ 条轨迹，仅采样计算量即约为 $2 L G N_s$ FLOP，且受限于内存带宽（Memory-Bound Decode）。

仅比较采样与打分计算量，当 $N_t < (G - 1) N_s$ 时（例如 $G = 8$ 且教师参数量小于学生的 $7$ 倍），OPD 在单步算力上即可低于 GRPO，同时每个词元获得远超 1 比特的稠密梯度监督。

| 维度 | 离线 SFT / 序列蒸馏 | 稀疏二值 RLVR（GRPO / DAPO） | 在线策略蒸馏（OPD） | 特权自蒸馏（OPSD） |
|---|---|---|---|---|
| **轨迹前缀来源** | 离线静态教师示范 | 当前学生在线采样（$G$ 条/题） | 当前学生在线采样 | 当前学生在线采样 |
| **监督信号密度** | 词元级独热标签 | 整条轨迹 $\le 1$ 比特终局奖励 | **词元级连续对数概率差** | **词元级特权对数概率差** |
| **暴露偏差** | 严重（$O(\epsilon T^2)$ 累积） | 无（同策略采样） | 无（同策略采样） | 无（同策略采样） |
| **超越教师上限能力** | 受限于教师示范 | **有**（可探索全新解法） | 受限于教师分布上限 | 受限于自身在特权上下文下的诊断能力 |
| **外部依赖** | 静态高质量示范集 | 可靠确定性验证器 / 沙盒 | 冻结强教师（词表须对齐） | 参考解或环境诊断特权上下文 $c_{\mathrm{priv}}$ |

---

## 4. 多轮工具交织强化学习（Search-R1 / ReTool / ToolRL）

当智能体在推理过程中可以主动调用外部检索、Python 解释器或业务 API 时，强化学习从单轮文本生成进入**多轮工具交织强化学习（Multi-Turn Agentic RL）**。这一步看似只是在循环里多拼了几段文本，在概率建模与梯度计算上却有一条绝对不能违反的红线。

### 4.1 轨迹概率分解与严格观察 Loss Masking（`mask=0`）

设第 $m = 1, \dots, M$ 轮中，模型在当前可见上下文 $h_m$ 下生成策略文本 $y^{(m)}$（包含思考与工具调用），外部环境根据完整状态返回观察 $o^{(m)}$（检索片段、代码 stdout/stderr 或 API 响应）。整条多轮轨迹 $\tau$ 的联合概率分解为（与 [第 41.4.1 节](../part13-agents-reasoning/chapter41/41-04.md) 式 41.11 一致）：

$$
p_\theta(\tau \mid x) = \prod_{m=1}^{M} \pi_\theta\!\left(y^{(m)} \mid h_m\right) \, P_{\mathrm{env}}\!\left(o^{(m)} \mid E_m, y^{(m)}\right).
$$

因为环境转移概率 $P_{\mathrm{env}}$ 不显式依赖策略参数 $\theta$，对其取对数梯度恒为零：

$$
\nabla_\theta \log P_{\mathrm{env}}\!\left(o^{(m)} \mid E_m, y^{(m)}\right) \equiv 0.
$$

将整条轨迹展平为词元序列 $z_1, \dots, z_L$，定义严格的二值动作损失掩码 $\kappa_t \in \{0, 1\}$：

- **$\kappa_t = 1$**：当且仅当词元 $z_t$ 由待训练策略 $\pi_\theta$ 亲自采样生成（助手思考 `<think>`、工具调用 `<tool_call>`、最终答案 `<answer>`）；
- **$\kappa_t = 0$**：对所有提示词元、框架注入的特殊分隔符，以及**全部环境/工具观察词元（`<tool_response>`、搜索正文、沙盒报错）严格置零**。

由此得到多轮轨迹的精确策略梯度与带掩码词元级代理目标：

$$
\nabla_\theta J(\theta \mid x) = \mathbb{E}_{\tau \mid x}\!\left[\sum_{t:\,\kappa_t=1} \hat{A}_t\,\nabla_\theta \log \pi_\theta(z_t \mid u_t)\right], \qquad \mathcal{L}_{\mathrm{masked}}(\theta) = -\frac{\sum_{i=1}^{G}\sum_{t=1}^{L_i} \kappa_{i,t}\,\ell_{i,t}(\theta)}{\sum_{i=1}^{G}\sum_{t=1}^{L_i} \kappa_{i,t}}.
$$

```mermaid
flowchart LR
    P["系统与用户提示<br/>mask = 0"] --> T1["第 1 轮思考与工具调用<br/>think + tool_call<br/>mask = 1 (计算梯度)"]
    T1 --> O1["环境观察 1<br/>检索片段 / 沙盒输出<br/>mask = 0 (梯度屏蔽, KV 可见)"]
    O1 --> T2["第 2 轮思考与修正调用<br/>think + tool_call<br/>mask = 1 (计算梯度)"]
    T2 --> O2["环境观察 2<br/>测试通过回执<br/>mask = 0 (梯度屏蔽, KV 可见)"]
    O2 --> ANS["最终回答提交<br/>answer<br/>mask = 1 (计算梯度)"]
    ANS --> V["确定性验证器<br/>输出轨迹奖励 R(tau)"]
```

**必须厘清的两个核心概念**：

1. **`mask=0` 绝不等于在注意力中隐藏观察**：工具输出 $o^{(m)}$ 依然完整留在因果前缀 $u_t$ 中。反向传播时，后续 $\kappa_{t'}=1$（$t' > t$）词元的损失依然会沿着注意力机制的 Key/Value 路径流过 $o^{(m)}$，从而教会模型**如何更好地阅读、筛选与利用工具反馈**；屏蔽的仅仅是「预测工具输出词元本身」的似然梯度。
2. **忘记 `mask=0` 会引发什么灾难？** 如 [第 41.4.2 节](../part13-agents-reasoning/chapter41/41-04.md) 的精确十二路径算例所证：把环境观察误纳入策略梯度会产生非零虚假梯度 $\mathbb{E}[R(o - p)] \neq 0$。在语言模型中，这会直接导致两个严重后果：

    - **幻觉伪造工具输出**：模型发现「只要序列里出现漂亮的工具返回值就能拿高分」，梯度推动模型自己背诵并伪造 `<tool_response>` 文本，而非改进查询策略；
    - **外部噪声毒化分布与错乱分母**：把上千词元的网页 HTML、冗长编译器 Traceback 计入损失与归一化分母，既引入剧烈离分布梯度冲击，又严重稀释真正决策词元的有效梯度权重。

### 4.2 最小自包含实现：多轮轨迹 Loss Mask 梯度不变性验证

以下代码展示如何在多轮工具轨迹上同时实现带严格 `mask=0` 的词元级 DAPO 损失与 OPD 稠密信号，并验证**篡改任意工具观察位置的对数概率不会对策略损失产生任何数值影响**（完整白盒子实验见 [`labs/07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py)）：

```python
from __future__ import annotations

import math


def masked_dapo_token_loss(
    log_pi: list[float],
    log_old: list[float],
    advantages: list[float],
    loss_mask: list[int],
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> float:
    """严格仅在 loss_mask == 1 的策略词元上聚合词元级 DAPO 损失。"""
    assert len(log_pi) == len(log_old) == len(advantages) == len(loss_mask)
    total_gain = 0.0
    active_tokens = 0
    for lp, lo, adv, m in zip(log_pi, log_old, advantages, loss_mask):
        if m == 0:
            continue
        ratio = math.exp(lp - lo)
        clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
        total_gain += min(ratio * adv, clipped * adv)
        active_tokens += 1
    assert active_tokens > 0, "trajectory must contain at least one trainable token"
    return -total_gain / active_tokens


def masked_opd_dense_returns(
    student_logp: list[float],
    teacher_logp: list[float],
    loss_mask: list[int],
) -> tuple[list[float], list[float]]:
    """计算带观察掩码的 OPD 逐词元即时奖励 r_t 与未来累积回报 G_t。"""
    n = len(student_logp)
    r_dense = [
        (pt - ps) if m == 1 else 0.0
        for ps, pt, m in zip(student_logp, teacher_logp, loss_mask)
    ]
    g_future = [0.0] * n
    running = 0.0
    for t in range(n - 1, -1, -1):
        if loss_mask[t] == 1:
            running += r_dense[t]
            g_future[t] = running
        else:
            g_future[t] = 0.0  # 工具观察位不产生策略更新权重
    return r_dense, g_future


def verify_mask_invariance() -> None:
    # 轨迹片段：[call_tok_1, call_tok_2, obs_tok_1, obs_tok_2, ans_tok_1]
    loss_mask = [1, 1, 0, 0, 1]
    log_old = [-0.5, -0.8, -4.2, -5.1, -0.3]
    log_pi_a = [-0.4, -0.7, -9.9, -0.1, -0.2]
    log_pi_b = [-0.4, -0.7, -0.1, -8.8, -0.2]  # 仅极端篡改 mask=0 的观察词元对数概率
    advs = [1.0, 1.0, 999.0, -999.0, 1.0]

    loss_a = masked_dapo_token_loss(log_pi_a, log_old, advs, loss_mask)
    loss_b = masked_dapo_token_loss(log_pi_b, log_old, advs, loss_mask)
    assert abs(loss_a - loss_b) < 1e-12, (loss_a, loss_b)
```

### 4.3 三类代表性多轮工具交织 RL 范式对照

| 代表范式 | 交织交互模板 | 外部环境与工具 | 奖励与掩码设计要点 |
|---|---|---|---|
| **Search-R1**（检索交织推理） | `<think> → <search> → <information> → ... → <answer>` | 向量/稀疏搜索引擎与知识语料库 | 对 `<information>` 严格 `mask=0`；以问答精确匹配 / F1 等终局可验证结果奖励驱动模型学会「何时查、如何改写多跳查询、何时停止检索」 |
| **ReTool**（代码解释器交织） | `<think> → <code> → <interpreter> → ... → <answer>` | 隔离 Python 执行沙盒（支持多步状态与超时熔断） | 对 `<interpreter>` 标准输出与异常堆栈严格 `mask=0`；激励模型把易错的数值计算、符号代数与枚举验证卸载给解释器，并在报错后自我调试 |
| **ToolRL**（通用多工具调用 RL） | `<think> → <tool_call> → <tool_response> → ... → <answer>` | 多域结构化 API / 函数工具集 | 采用分解式精细奖励（格式合法性、工具名称匹配、参数键与值匹配、端到端状态达成），避免冷启动阶段纯二值奖励全零导致无法探索 |

### 4.4 奖励作弊（Reward Hacking）诊断与防御体系

在多轮 Agentic RL 中，优化器会以极高效率找到奖励函数与验证器的一切漏洞（详见 [第 35.6 节 奖励过度优化](../part11-preference-verification/chapter35/35-06.md)）。下表总结了五类高频作弊模式及其硬性工程防线：

| 奖励作弊模式 | 模型钻空子的典型行为 | 硬性工程防御 |
|---|---|---|
| **格式刷分（Format Gaming）** | 当格式奖励为独立正加项时，模型反复发出无意义的合法 `<tool_call>` 空查询，或写满正确格式外壳却敷衍答案 | 把格式合法设为**前置门控（乘性条件）**而非独立叠加分，或仅在极早期短暂启用后衰减至 $0$；评估日志必须拆分记录 `parse_ok`、`tool_exec_ok` 与条件正确率 $P(\text{correct} \mid \text{parse\_ok})$ |
| **伪造观察闭环（Observation Spoofing）** | 模型不等待真实执行器，在单次生成中自己连续输出 `</tool_call><tool_response>{"ok":true}</tool_response>` | 推理采样器将 `</tool_call>` 设为**强制停机词（Stop Sequence）**，命中立刻截断并交由真实沙盒执行；严格屏蔽模型自生成的观察标记，并保证环境注入词元 `mask=0` |
| **篡改测试与验证器（Verifier Tampering）** | 代码 RL 中修改测试文件、重写 `assert`、直接读取评分脚本或输出多个 `\boxed{}` 碰运气 | 隐藏评测测试套件位于沙盒可写目录之外（只读隔离）；对数学答案采用严格单末位方框解析器（见 [`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py)）；审计提交补丁的允许修改路径白名单 |
| **无意义拉长与刷工具（Over-Thinking / Tool Spam）** | 利用无成本工具反复重复查询，或在长回答更容易凑巧命中关键词时无节制拉长 CoT | 组合使用 DAPO 过长软惩罚 + 最大工具调用轮次上限 $M_{\max}$ + 独立监控「准确率 vs 平均词元数 / 平均工具调用次数」帕累托前沿 |
| **推训引擎数值漂移（Rollout–Train Mismatch）** | 采样端用低精度推理引擎（如 FP8 vLLM/SGLang）、训练端用 BF16 FSDP/Megatron，导致相同参数下 $\pi_{\mathrm{train}} \neq \pi_{\mathrm{rollout}}$，隐式破坏同策略假设并放大 $\rho_{i,t}$ 离群值 | 显式记录采样端 `rollout_logp` 与训练端重算 `train_logp` 之间的 KL / 最大比率偏移；在 MoE 或大漂移场景下采用序列级 GSPO 或截断重要性加权（CISPO / TIS），并定期校准两端模板与数值核一致性 |

---

## 5. Agentic RL 与在线蒸馏工程检查清单

- [ ] **Loss Mask 单元测试**：对每一类工具模板编写自动化断言，确保系统提示、用户提示、框架分隔符、工具返回观察与填充位（Padding）的 `loss_mask` 严格为 `0`，且扰动这些位置的对数概率时总损失变化量 $< 10^{-12}$。
- [ ] **采样停机词与观察隔离**：确认推理引擎在工具调用结束标记处强制停止生成，杜绝模型自写 `<tool_response>` 跳过真实执行。
- [ ] **验证器严格性与防作弊审计**：分别记录 `parse_ok`、截断率、工具执行成功率与终局正确率；在训练前构造对抗样例集（多方框、尾随文本、异常数值、篡改测试补丁）验证得分器全量拒斥。
- [ ] **优化健康度核心监控**：实时追踪策略熵（防熵坍缩）、裁剪触发比例（Clip Fraction）、动态采样零方差组丢弃率、平均响应长度、有效动作词元占比以及采样端与训练端对数概率差（`rollout_train_kl`）。
- [ ] **架构匹配算法选择**：稠密模型长推理优先基线 DAPO / CISPO；MoE 或超长 CoT 场景重点评估序列级比率 GSPO 并相应下调 $\varepsilon$ 量级。
- [ ] **OPD / OPSD 对齐审计**：确认师生词表、聊天模板、BOS/EOS 停止编号完全对齐（参见 [第 36 章导言](../part11-preference-verification/chapter36/README.md) 结束编号错位案例）；教师支路强制 `no_grad`；OPSD 严查特权上下文无泄露并在变数扰动测试集上验证真实泛化。

---

## 6. 延伸阅读与配套实验

- **教材核心章节**：
    - [第 35 章 偏好优化与强化学习](../part11-preference-verification/chapter35/README.md)（[35.2 语言模型规模下使用 PPO 的 RLHF](../part11-preference-verification/chapter35/35-02.md) · [35.4 使用可验证奖励的强化学习](../part11-preference-verification/chapter35/35-04.md) · [35.6 奖励过度优化](../part11-preference-verification/chapter35/35-06.md)）
    - [第 36 章 蒸馏与推理](../part11-preference-verification/chapter36/README.md)（[36.2 同策略蒸馏](../part11-preference-verification/chapter36/36-02.md) · [36.3 训练推理模型](../part11-preference-verification/chapter36/36-03.md) · [36.4 验证器与过程监督](../part11-preference-verification/chapter36/36-04.md)）
    - [第 41 章 智能体与工具使用](../part13-agents-reasoning/chapter41/README.md)（[41.4 用强化学习训练智能体](../part13-agents-reasoning/chapter41/41-04.md)）
    - [第 44 章 智能体的搜索与自改进](../part13-agents-reasoning/chapter44/README.md)（[44.1 从轨迹中提取反馈](../part13-agents-reasoning/chapter44/44-01.md) · [44.5 从成功与失败中学习策略](../part13-agents-reasoning/chapter44/44-05.md)）
- **关联前沿专题**：
    - [前沿工程专题总览](../frontier-engineering.md)
    - [专题一：上下文工程、Prompt Caching 与长程记忆治理](context-engineering.md)
    - [专题二：Agent Harness、MCP/A2A 协议、Agent Skills 与 Coding/GUI Agent](agent-harness-protocols.md)
- **零 GPU 白盒子实战实验**：
    - [白盒子实战实验指南](../labs-guide.md)
    - [`labs/02_grpo_rlvr_verifier.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/02_grpo_rlvr_verifier.py)（严格 `\boxed{}` 有理数验证器、GRPO / LOO 组优势、DAPO 动态采样与 Clip-Higher 解析验证）
    - [`labs/07_opd_and_tool_rl_masking.py`](https://github.com/SIITW/d2l-extended/blob/main/labs/07_opd_and_tool_rl_masking.py)（多轮工具轨迹 `mask=0` 零梯度不变性与 OPD 逆向 KL 词元级稠密信用分配验证）
