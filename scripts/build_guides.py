#!/usr/bin/env python3
"""Generate the fourth-phase study/maintenance pages for docs/.

Outputs:
  docs/learning-paths.md       按研究方向划分的学习路线
  docs/knowledge-graph.md      全书知识图谱与先修关系
  docs/architecture-index.md   模型架构图索引（从 docs/ 中抽取 TikZ 图题注）
  docs/classic-papers.md       经典论文与章节对应表
  docs/math-cheatsheet.md      数学公式速查
  docs/errata.md               社区勘误与版本记录
  docs/downloads.md            章节独立下载说明
  references/knowledge-graph.json, references/classic-papers.json

Usage (from the repository root): python3 scripts/build_guides.py
"""

from __future__ import annotations

import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
REF = os.path.join(REPO, "references")

PART_RE = re.compile(r"^##\s+(第\s*\d+\s*篇.*)$")
CHAPTER_RE = re.compile(r"^###\s+(第\s*\d+\s*章.*)$")
ITEM_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\(([^)#\s]+)(?:#[^)]*)?\)\s*$")


def parse_chapters():
    parts = []
    cur_p = None
    cur_c = None
    with open(os.path.join(DOCS, "contents.md"), encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            m = PART_RE.match(line)
            if m:
                cur_p = {"title": m.group(1).strip(), "chapters": []}
                parts.append(cur_p)
                continue
            m = CHAPTER_RE.match(line)
            if m and cur_p is not None:
                cur_c = {"title": m.group(1).strip(), "items": []}
                cur_p["chapters"].append(cur_c)
                continue
            m = ITEM_RE.match(line)
            if m and cur_c is not None:
                cur_c["items"].append((m.group(1).strip(), m.group(2).strip()))
    out = {}
    order = []
    for pi, p in enumerate(parts, 1):
        for c in p["chapters"]:
            m = re.search(r"第\s*(\d+)\s*章", c["title"])
            num = int(m.group(1))
            short = re.sub(r"^第\s*\d+\s*章[\s　]*", "", c["title"]).strip()
            cdir = os.path.dirname(c["items"][0][1])
            out[num] = {
                "num": num, "title": c["title"], "short": short,
                "part": p["title"], "part_no": pi, "dir": cdir,
                "readme": cdir + "/README.md", "items": c["items"],
            }
            order.append(num)
    return out, order


CHAPTERS, ORDER = parse_chapters()

PREREQS = {
    1: [], 17: [1], 18: [1, 17], 2: [1], 3: [2], 4: [2, 3], 5: [1, 4],
    6: [4, 5], 7: [6], 8: [7], 9: [4], 10: [9], 11: [10], 12: [9, 10],
    13: [4, 5], 14: [5, 15], 15: [5], 16: [4, 13], 19: [2, 4, 17, 18],
    20: [1, 18], 21: [20], 22: [4, 19, 20, 21], 23: [20], 24: [20, 17],
    25: [20, 24], 26: [1, 2, 19], 27: [26, 4], 28: [9, 11],
    29: [10, 11, 28], 30: [9, 28], 31: [11, 30], 32: [5, 14, 15],
    33: [14, 32], 34: [28, 31], 35: [26, 34], 36: [34, 37],
    37: [31, 34], 38: [32, 37], 39: [32, 38], 40: [11, 12, 28],
    41: [28, 34], 42: [29, 41], 43: [41], 44: [41, 43], 45: [41, 43, 44],
    46: [41, 44], 47: [4, 6], 48: [47], 49: [47, 34], 50: [49],
    51: [49, 34], 52: [10, 11, 29], 53: [9, 11, 29], 54: [4, 10],
    55: [6, 54], 56: [3, 54], 57: [56, 29], 58: [3, 4], 59: [9, 20],
    60: [17, 18, 20], 61: [20, 47, 60], 62: [4, 47], 63: [47, 61],
    64: [20, 47, 60, 63], 65: [28, 64, 70], 66: [64, 65],
    67: [7, 8, 11], 68: [7, 8, 11], 69: [7, 8, 11, 64], 70: [7, 9, 11],
    71: [11, 29, 49], 72: [64, 70, 71], 73: [4, 7, 11], 74: [20, 25],
    75: [4, 7, 73], 76: [26, 27, 47, 60], 77: [26, 27, 41, 76],
    78: [41, 69, 76, 77], 79: [27, 41, 71, 78], 80: [26, 27],
    81: [4, 18, 20, 60], 82: [17, 54, 55], 83: [4, 7, 55, 82],
    84: [9, 81], 85: [7, 64, 81], 86: [4, 20, 25, 34],
    87: [25, 45, 51, 86],
}


def short_title(n: int) -> str:
    return CHAPTERS[n]["short"]


def clink(n: int, prefix: str = "") -> str:
    return "[第 %d 章 %s](%s%s/README.md)" % (n, short_title(n), prefix, CHAPTERS[n]["dir"])


def cnum(n: int) -> str:
    return "第 %d 章" % n


def clink_short(n: int) -> str:
    return "[%d %s](%s/README.md)" % (n, short_title(n), CHAPTERS[n]["dir"])


def successors():
    succ = {n: [] for n in CHAPTERS}
    for n in sorted(CHAPTERS):
        for p in PREREQS[n]:
            if p in succ:
                succ[p].append(n)
    return succ


ROUTES = [
    {
        "id": "llm", "title": "路线 A：大模型与智能体全栈",
        "audience": "希望系统理解并动手构建大语言模型、微调对齐、推理部署与智能体的读者。",
        "goal": "从数学与神经网络基础出发，走通 Transformer → 预训练 → 微调/对齐 → 推理与系统 → 智能体与记忆的完整链路。",
        "weeks": "建议 16–24 周（视基础可跳过前半段）",
        "stages": [
            ("基础数学与神经网络", [1, 17, 18, 2, 3, 4, 5], "张量运算、自动微分、概率与优化；把线性回归、softmax 与 MLP 的训练闭环写一遍。"),
            ("序列、注意力与 Transformer", [9, 10, 11, 12, 40], "从自回归序列建模走到注意力、Transformer 与状态空间/进阶架构。"),
            ("语言模型数据与预训练", [28, 29, 30, 31], "分词与数据混合、编码器表示、预训练目标与扩展规律。"),
            ("微调、偏好对齐与推理", [34, 35, 46], "参数高效微调、RLHF/DPO 偏好优化、推理模型与验证器。"),
            ("训练系统与高效推理", [14, 32, 33, 36, 37, 38, 39], "硬件与并行、蒸馏压缩、KV 缓存/投机解码与推理服务。"),
            ("智能体、记忆与工具", [41, 42, 43, 44, 45], "工具调用、检索与长期记忆、多智能体协作、自我改进与评估安全。"),
        ],
    },
    {
        "id": "vision", "title": "路线 B：计算机视觉与多模态生成",
        "audience": "做视觉、视频、三维与生成模型，或希望转向多模态大模型的读者。",
        "goal": "掌握卷积/注意力视觉骨干，再延伸到检测分割、视频、三维、扩散与多模态对齐。",
        "weeks": "建议 14–20 周",
        "stages": [
            ("基础与卷积网络", [1, 2, 3, 4, 5, 6, 7, 8], "反向传播与优化基础，卷积、现代骨干与经典视觉任务。"),
            ("注意力与 Transformer 视觉", [10, 11, 12, 48, 49], "自注意力、ViT/视觉 Transformer 的出发点、自监督与迁移学习。"),
            ("检测、分割、三维与视频", [67, 68, 69], "现代检测与可提示分割、神经渲染与三维视觉、视频理解与生成。"),
            ("生成模型与多模态", [47, 60, 61, 63, 64, 65, 66], "自编码器、扩散/流匹配、自回归生成与混合生成范式。"),
            ("语音、语言-视觉与应用", [70, 71, 72, 85], "语音与音频表示、跨模态对齐、融合生成与成像逆问题。"),
        ],
    },
    {
        "id": "rl", "title": "路线 C：强化学习、世界模型与具身智能",
        "audience": "研究决策智能、机器人、游戏博弈与世界模型的读者。",
        "goal": "从强化学习基础与优化理论走到深度 RL、世界模型、具身智能与博弈搜索。",
        "weeks": "建议 14–20 周",
        "stages": [
            ("数学与学习基础", [1, 2, 4, 18, 19, 20], "概率、期望、梯度与优化，为 Bellman 方程和策略梯度做准备。"),
            ("强化学习基础", [26, 27, 13], "MDP、值函数/策略梯度、DQN/PPO 等深度强化学习算法。"),
            ("偏好优化与智能体", [35, 41, 43, 44, 45], "RLHF/DPO、工具使用、多智能体、搜索与自我改进。"),
            ("动力学与世界模型", [60, 76, 77, 78], "ODE/SDE 与生成流；从潜在动力学到想象、搜索和可交互模拟。"),
            ("具身智能与博弈", [71, 79, 80], "视觉语言动作模型、具身智能以及 AlphaGo 到隐藏信息博弈。"),
        ],
    },
    {
        "id": "systems", "title": "路线 D：大模型系统与高效推理",
        "audience": "关注训练/推理工程、硬件、分布式并行与模型压缩的读者。",
        "goal": "理解算力、显存、带宽与通信约束，掌握并行训练、压缩、高效推理与服务系统。",
        "weeks": "建议 12–18 周",
        "stages": [
            ("系统预备", [1, 4, 5, 14, 15, 17, 18, 19], "张量/计算图、框架机制、数值分析、性能剖析与优化基础。"),
            ("硬件与单机内存", [32, 13, 20], "加速器、内存层级、roofline 与数值精度。"),
            ("分布式并行训练", [33], "数据/张量/流水线/专家并行与通信拓扑。"),
            ("压缩与高效推理", [37, 36, 38], "量化/剪枝、蒸馏、KV 缓存管理、投机解码与批处理。"),
            ("推理服务与微调部署", [39, 34, 35], "调度与 PagedAttention 式服务、微调与对齐的工程化。"),
        ],
    },
    {
        "id": "math", "title": "路线 E：数学基础与理论",
        "audience": "希望补牢数学、读懂证明与推导，或为研究新方法做准备的读者。",
        "goal": "把线性代数、微积分与自动微分、优化、概率统计、信息论与动力学串成一条理论主线。",
        "weeks": "建议 12–16 周（可与任何应用路线并行）",
        "stages": [
            ("线性代数与微积分", [17, 18], "矩阵分解、谱理论、SVD、梯度/Jacobian/Hessian 与反向模式自动微分。"),
            ("优化理论", [19, 22], "凸性、光滑/强凸、条件数、动量/二阶方法与随机优化收敛。"),
            ("概率统计与信息论", [20, 21, 23, 24, 25], "指数族、集中不等式、MLE/MAP、熵/KL/f-散度、互信息与风险决策。"),
            ("动力学、流与扩散", [60], "ODE/SDE、连续性方程、score 与概率流。"),
            ("理论应用与科学计算", [2, 3, 4, 47, 81], "回到线性模型、泛化、表示学习与神经算子。"),
        ],
    },
    {
        "id": "science", "title": "路线 F：科学智能、几何深度学习与分子",
        "audience": "对 AI for Science、分子/材料、蛋白质、天气与几何深度学习感兴趣的读者。",
        "goal": "掌握图/等变网络与生成动力学，再进入分子表示、蛋白质结构、神经算子与气象预报。",
        "weeks": "建议 14–18 周",
        "stages": [
            ("基础与表示", [1, 2, 3, 4, 5, 17, 18, 20, 47], "微积分、概率、优化与自编码器基础。"),
            ("图与几何深度学习", [54, 55, 82], "图神经网络、等变网络与分子/材料几何表示。"),
            ("动力学与生成", [60, 64, 85], "SDE/流匹配、扩散模型与成像逆问题。"),
            ("科学应用", [81, 83, 84, 70], "神经算子、AlphaFold 与蛋白质结构、天气/地球系统与声学信号。"),
            ("信号与数据基础", [59, 58], "时间序列、表格与稀有事件处理。"),
        ],
    },
    {
        "id": "trust", "title": "路线 G：可信、安全与上线维护",
        "audience": "关注模型可靠性、可解释性、隐私公平与生产运维的读者。",
        "goal": "覆盖校准与不确定性、对抗鲁棒、可解释与因果、持续学习、隐私公平与上线后的模型维护。",
        "weeks": "建议 10–14 周",
        "stages": [
            ("基础与风险意识", [3, 4, 20, 25], "分类损失、泛化、概率统计与风险决策。"),
            ("对齐、评估与安全", [34, 35, 41, 43, 44, 45], "微调、偏好优化、智能体评估与安全。"),
            ("可解释、因果与鲁棒", [73, 74, 75], "特征归因与机制分析、因果推断、对抗鲁棒与失效分析。"),
            ("迁移、持续学习与隐私公平", [49, 50, 51, 86], "领域适应、元学习、遗忘与持续学习、联邦学习与公平。"),
            ("上线后的模型维护", [87], "数据质量、监控、漂移与回滚。"),
        ],
    },
]

DOMAINS = [
    ("域一：基础与架构主线", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40, 47, 48, 54, 55]),
    ("域二：语言模型、系统与智能体", [10, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 71, 72]),
    ("域三：生成、多模态与科学", [47, 57, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 81, 82, 83, 84, 85]),
    ("域四：强化学习、世界模型与可信", [13, 19, 20, 25, 26, 27, 35, 41, 44, 45, 51, 73, 74, 75, 76, 77, 78, 79, 80, 86, 87]),
]


def route_mermaid(route):
    # Vertical layout: 5-6 single-row stages in a wide LR chain shrink to an
    # unreadable ~40 px strip at 688 px content width; stacking them keeps
    # labels legible on desktop and mobile.
    lines = ["flowchart TB"]
    prev = None
    for idx, (name, nums, _why) in enumerate(route["stages"], 1):
        node = "S%d" % idx
        label = name.replace('"', "'")
        lines.append('    %s["%s<br/>%s"]' % (node, label, " ".join("第%d章" % n for n in nums[:4]) + ("…" if len(nums) > 4 else "")))
        if prev:
            lines.append("    %s --> %s" % (prev, node))
        prev = node
    return "\n".join(lines)


def build_learning_paths():
    lines = [
        "# 按研究方向划分的学习路线",
        "",
        "全书 **21 篇 · 87 章** 体量很大，不必从头读到尾。本页按研究方向给出 7 条推荐路线：",
        "每条路线把章节分成若干阶段，给出阅读顺序与理由；章号链接到对应章首页，点击后可进入各节。",
        "路线只表示**推荐学习顺序**，不是硬性先修要求——有基础的读者可以按需跳读。",
        "",
        "> 配套页面：[知识图谱与先修关系](knowledge-graph.md) · [模型架构图索引](architecture-index.md) ·",
        "> [经典论文与章节对应表](classic-papers.md) · [数学公式速查](math-cheatsheet.md) · [完整目录](contents.md)",
        "",
        "## 路线速览",
        "",
        "| 路线 | 适合谁 | 建议周数 | 阶段数 |",
        "|---|---|---|---:|",
    ]
    for r in ROUTES:
        lines.append("| [%s](#%s) | %s | %s | %d |" % (r["title"], r["id"], r["audience"], r["weeks"], len(r["stages"])))
    lines.append("")
    for r in ROUTES:
        lines += [
            '<a id="%s"></a>' % r["id"],
            "",
            "## " + r["title"],
            "",
            "**适合读者**：%s" % r["audience"],
            "",
            "**目标**：%s" % r["goal"],
            "",
            "**建议节奏**：%s" % r["weeks"],
            "",
            "~~~mermaid",
            route_mermaid(r),
            "~~~",
            "",
        ]
        for idx, (name, nums, why) in enumerate(r["stages"], 1):
            lines += ["### 阶段 %d　%s" % (idx, name), "", why, ""]
            lines.append("| 章 | 标题 | 在路线中的作用 |")
            lines.append("|---:|---|---|")
            for n in nums:
                lines.append("| %d | %s | %s |" % (n, clink_short(n), why))
            lines.append("")
    lines += [
        "## 如何组合路线",
        "",
        "- **只关心大模型应用**：路线 A 的「基础数学与神经网络」可先读第 1、2、3、4、10、11 章，再进入「语言模型数据与预训练」及之后的阶段。",
        "- **数学较弱但想做研究**：先走路线 E 前两个阶段，再回到路线 A 或 B。",
        "- **做系统/推理工程**：路线 D 为主线，用路线 A 的「序列、注意力」与「语言模型数据」补背景。",
        "- **做交叉学科**：路线 F 为主线，按需补路线 C 的强化学习与路线 B 的生成模型。",
        "",
        "各章的先后依赖见 [知识图谱与先修关系](knowledge-graph.md)；机器可读版本见",
        "[references/learning-paths.json](https://github.com/SIITW/d2l-extended/blob/main/references/learning-paths.json)。",
        "",
    ]
    with open(os.path.join(DOCS, "learning-paths.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    data = []
    for r in ROUTES:
        data.append({
            "id": r["id"], "title": r["title"], "audience": r["audience"], "goal": r["goal"],
            "weeks": r["weeks"],
            "stages": [{"name": name, "chapters": nums, "why": why} for name, nums, why in r["stages"]],
        })
    with open(os.path.join(REF, "learning-paths.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def validate_graph():
    assert set(PREREQS) == set(CHAPTERS), "prereq keys differ from chapters"
    for n, ps in PREREQS.items():
        for p in ps:
            assert p in CHAPTERS, (n, p)


def build_knowledge_graph():
    validate_graph()
    succ = successors()
    nodes = []
    edges = []
    for n in ORDER:
        nodes.append({
            "chapter": n, "title": CHAPTERS[n]["title"], "short": CHAPTERS[n]["short"],
            "part": CHAPTERS[n]["part"], "path": CHAPTERS[n]["readme"],
            "prerequisites": PREREQS[n], "successors": succ[n],
        })
        for p in PREREQS[n]:
            edges.append({"from": p, "to": n, "relation": "recommended_prerequisite"})
    with open(os.path.join(REF, "knowledge-graph.json"), "w", encoding="utf-8") as fh:
        json.dump({"nodes": nodes, "edges": edges, "note": "推荐先修关系（编者按全书安排整理），非形式化定理依赖"}, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    lines = [
        "# 全书知识图谱与先修关系",
        "",
        "本页把 87 章之间的**推荐先修关系**画成图谱，并给出逐章先修/后继表。",
        "边的含义是「先学 from，再学 to 会更顺」；它来自全书编排与概念依赖（数学 → 神经网络 → 架构 → 系统/应用/前沿），",
        "不是形式化的定理依赖关系。",
        "",
        "> 配套页面：[按研究方向划分的学习路线](learning-paths.md) · [模型架构图索引](architecture-index.md) ·",
        "> [经典论文与章节对应表](classic-papers.md) · [数学公式速查](math-cheatsheet.md)",
        "> 机器可读数据：[references/knowledge-graph.json](https://github.com/SIITW/d2l-extended/blob/main/references/knowledge-graph.json)",
        "",
        "## 怎么读这张图",
        "",
        "- **节点** = 章；**箭头** = 推荐先修（A --> B 表示建议先读 A 再读 B）。",
        "- 图中只画「推荐主干」：每条边都在后续表与 JSON 中可查。",
        "- 同一个概念常有多条等价路径（例如线性代数可从第 17 章或第 1.3 节进入），按路线选一条即可。",
        "",
    ]
    for title, nums in DOMAINS:
        lines += ["## " + title, "", "~~~mermaid", "flowchart TD"]
        for n in nums:
            label = "%d %s" % (n, short_title(n).replace('"', "'"))
            lines.append('    C%d["%s"]' % (n, label))
        for n in nums:
            for p in PREREQS[n]:
                if p in nums:
                    lines.append("    C%d --> C%d" % (p, n))
        lines += ["~~~", ""]

    lines += [
        "## 逐章先修与后继",
        "",
        "| 章 | 标题 | 先修章（建议） | 直接后继（可选） |",
        "|---:|---|---|---|",
    ]
    for n in ORDER:
        pre = "、".join(clink_short(p) for p in PREREQS[n]) or "—"
        suc = "、".join("[%d](%s/README.md)" % (s, CHAPTERS[s]["dir"]) for s in succ[n]) or "—"
        lines.append("| %d | %s | %s | %s |" % (n, clink_short(n), pre, suc))
    lines += [
        "",
        "## 关键先修链（考试/备课可参考）",
        "",
        "1. **数学主干**：第 1 章 → 第 17 章（线性代数）→ 第 18 章（微积分与自动微分）→ 第 19 章（优化）→ 第 20 章（概率统计）→ 第 21 章（信息论）。",
        "2. **深度学习主干**：第 2、3、4 章 → 第 5 章 → 第 6、7 章 → 第 9、10 章 → 第 11 章（Transformer）→ 第 12、40 章（进阶架构）。",
        "3. **大模型主干**：第 11 章 → 第 30 章（数据）→ 第 31 章（预训练）→ 第 34 章（微调）→ 第 35 章（偏好优化）→ 第 36–39 章（压缩、推理、服务）→ 第 41–45 章（智能体）。",
        "4. **生成主线**：第 47 章 → 第 60 章（动力学/流）→ 第 61 章（隐变量模型）→ 第 63 章（GAN）→ 第 64–66 章（扩散/自回归生成）。",
        "5. **决策主线**：第 26 章 → 第 27 章 → 第 35 章 → 第 76–80 章（世界模型、具身智能、博弈）。",
        "",
    ]
    with open(os.path.join(DOCS, "knowledge-graph.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


ARCH_KW = re.compile(
    r"架构|结构|模型|网络|流程|框架|系统|管线|流水线|解码器|编码器|注意力|Transformer|卷积|扩散|"
    r"生成器|判别器|自编码|U-?Net|Mamba|状态空间|LSTM|GRU|RNN|MLP|感知机|ResNet|AlexNet|VGG|"
    r"GoogLeNet|DenseNet|ViT|CLIP|AlphaFold|图神经|神经算子|世界模型|智能体|专家|MoE|LoRA|"
    r"蒸馏|量化|采样器|骨干|模块|层|块|示意|原理|计算图|数据流|训练循环|推理"
)


def build_architecture_index():
    rows = []
    for dp, dn, fn in os.walk(DOCS):
        if not re.search(r"/chapter\d+$", dp):
            continue
        chdir = os.path.basename(dp)
        m = re.match(r"chapter(\d+)$", chdir)
        ch = int(m.group(1)) if m else 0
        for f in sorted(fn):
            if not f.endswith(".md") or f == "README.md":
                continue
            page = os.path.relpath(os.path.join(dp, f), DOCS).replace(os.sep, "/")
            lines = open(os.path.join(dp, f), encoding="utf-8").read().splitlines()
            for i, l in enumerate(lines):
                mi = re.match(r"^!\[(.*?)\]\(([^)]+)\)", l)
                if not mi or "assets/tikz" not in mi.group(2):
                    continue
                cap = ""
                for j in range(i + 1, min(i + 4, len(lines))):
                    if lines[j].strip() and not lines[j].startswith("<"):
                        cap = lines[j].strip()
                        break
                if not cap.startswith("**图"):
                    continue
                body = re.sub(r"^\*\*图[^*]*\*\*[　\s]*", "", cap)
                title = re.split(r"[.。]", body)[0].strip()
                if not title or not ARCH_KW.search(title):
                    continue
                anchor = ""
                for j in range(max(0, i - 4), i):
                    ma = re.search(r'<a id="([^"]+)"></a>', lines[j])
                    if ma:
                        anchor = ma.group(1)
                img = mi.group(2)
                rows.append({"chapter": ch, "title": title, "page": page, "anchor": anchor, "image": img})
    rows.sort(key=lambda r: (r["chapter"], r["page"], r["anchor"]))
    lines = [
        "# 模型架构图索引",
        "",
        "本页从 docs/ 的章首页与正文中自动抽取 **TikZ 架构/结构图**（1459 幅 TikZ 图中的架构、网络结构、",
        "计算图、系统流水线等），按章号排列。题注、所在节与 SVG 原图均可点击。",
        "",
        "> 抽取规则见 scripts/build_guides.py（按题注标题关键词筛选，共选取 %d 幅图，覆盖 %d 章；"
        "完整 1459 幅 TikZ 图可按章在 docs/ 正文与 assets/tikz/ 中查看）。" % (len(rows), len({r["chapter"] for r in rows})),
        "",
        "| 章 | 模型/架构图 | 所在节 | SVG |",
        "|---:|---|---|---|",
    ]
    for r in rows:
        page = r["page"]
        anchor = ("#" + r["anchor"]) if r["anchor"] else ""
        img = r["image"]
        img_rel = "../assets/" + img.split("../assets/")[-1] if "../assets/" in img else img
        lines.append("| %d | %s | [%s](%s%s) | [SVG](%s) |" % (
            r["chapter"], r["title"], os.path.basename(page).replace(".md", ""), page, anchor, img_rel))
    lines.append("")
    with open(os.path.join(DOCS, "architecture-index.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 经典论文与章节对应表
# ---------------------------------------------------------------------------
# 结构：(年份, 作者, 标题, 发表出处, 对应章节列表, 链接)
PAPERS = [
    (2009, "Hastie, Tibshirani & Friedman", "The Elements of Statistical Learning (2nd ed.)", "Springer", [1, 2, 20], "https://hastie.su.domains/ElemStatLearn/"),
    (1970, "Hoerl & Kennard", "Ridge Regression: Biased Estimation for Nonorthogonal Problems", "Technometrics 12(1), 55–67", [2], ""),
    (1996, "Tibshirani", "Regression Shrinkage and Selection via the Lasso", "JRSS-B 58(1), 267–288", [2, 58], "https://doi.org/10.1111/j.2517-6161.1996.tb02080.x"),
    (2001, "Bishop", "Pattern Recognition and Machine Learning", "Springer", [20, 23, 24], ""),
    (2012, "Murphy", "Machine Learning: A Probabilistic Perspective", "MIT Press", [20], ""),
    (1986, "Rumelhart, Hinton & Williams", "Learning representations by back-propagating errors", "Nature 323, 533–536", [4, 5, 18], "https://doi.org/10.1038/323533a0"),
    (1989, "Cybenko", "Approximation by superpositions of a sigmoidal function", "Mathematics of Control, Signals and Systems 2, 303–314", [4, 22], "https://doi.org/10.1007/BF02551274"),
    (1989, "LeCun et al.", "Backpropagation applied to handwritten zip code recognition", "Neural Computation 1(4), 541–551", [5, 6], ""),
    (1991, "Hornik", "Approximation capabilities of multilayer feedforward networks", "Neural Networks 4(2), 251–257", [22], ""),
    (1998, "Cortes & Vapnik", "Support-vector networks", "Machine Learning 20, 273–297", [3], ""),
    (1998, "LeCun et al.", "Gradient-based learning applied to document recognition", "Proceedings of the IEEE 86(11), 2278–2324", [6, 8], ""),
    (2000, "Hastie & Tibshirani", "Multi-class AdaBoost", "Statistics and Its Interface 2, 349–360", [3], ""),
    (1951, "Robbins & Monro", "A stochastic approximation method", "Annals of Mathematical Statistics 22(3), 400–407", [13, 19], ""),
    (1983, "Nesterov", "A method of solving a convex programming problem with convergence rate O(1/k^2)", "Soviet Mathematics Doklady 27, 372–376", [13, 19], ""),
    (2010, "Glorot & Bengio", "Understanding the difficulty of training deep feedforward neural networks", "AISTATS 2010", [4, 22], ""),
    (2012, "Hinton et al.", "Improving neural networks by preventing co-adaptation of feature detectors", "arXiv preprint", [4, 7], "https://arxiv.org/abs/1207.0580"),
    (2014, "Kingma & Ba", "Adam: A Method for Stochastic Optimization", "ICLR 2015", [13, 19], "https://arxiv.org/abs/1412.6980"),
    (2014, "Srivastava et al.", "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", "JMLR 15, 1929–1958", [4, 7], ""),
    (2015, "He et al.", "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", "ICCV 2015", [4, 7, 22], "https://arxiv.org/abs/1502.01852"),
    (2017, "Loshchilov & Hutter", "Decoupled Weight Decay Regularization", "ICLR 2019", [13, 19], "https://arxiv.org/abs/1711.05101"),
    (2012, "Krizhevsky, Sutskever & Hinton", "ImageNet Classification with Deep Convolutional Neural Networks", "NeurIPS 2012", [7], ""),
    (2014, "Zeiler & Fergus", "Visualizing and Understanding Convolutional Networks", "ECCV 2014", [8, 73], "https://arxiv.org/abs/1311.2901"),
    (2014, "Donahue et al.", "DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition", "ICML 2014", [8, 49], "https://arxiv.org/abs/1310.1531"),
    (2014, "Simonyan & Zisserman", "Very Deep Convolutional Networks for Large-Scale Image Recognition", "ICLR 2015", [7], "https://arxiv.org/abs/1409.1556"),
    (2014, "Long et al.", "Fully Convolutional Networks for Semantic Segmentation", "CVPR 2015", [67], "https://arxiv.org/abs/1411.4038"),
    (2015, "Szegedy et al.", "Going Deeper with Convolutions", "CVPR 2015", [7], "https://arxiv.org/abs/1409.4842"),
    (2015, "Ronneberger, Fischer & Brox", "U-Net: Convolutional Networks for Biomedical Image Segmentation", "MICCAI 2015", [67, 85], "https://arxiv.org/abs/1505.04597"),
    (2016, "Ioffe & Szegedy", "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", "ICML 2015", [4, 7], "https://arxiv.org/abs/1502.03167"),
    (2016, "He et al.", "Deep Residual Learning for Image Recognition", "CVPR 2016", [7], "https://arxiv.org/abs/1512.03385"),
    (2016, "He et al.", "Identity Mappings in Deep Residual Networks", "ECCV 2016", [7], "https://arxiv.org/abs/1603.05027"),
    (2016, "Huang et al.", "Deep Networks with Stochastic Depth", "ECCV 2016", [7], "https://arxiv.org/abs/1603.09382"),
    (2016, "Gatys, Ecker & Bethge", "Image Style Transfer Using Convolutional Neural Networks", "CVPR 2016", [8], ""),
    (2016, "Johnson, Alahi & Fei-Fei", "Perceptual Losses for Real-Time Style Transfer and Super-Resolution", "ECCV 2016", [8, 85], "https://arxiv.org/abs/1603.08155"),
    (2017, "Huang et al.", "Densely Connected Convolutional Networks", "CVPR 2017", [7], "https://arxiv.org/abs/1608.06993"),
    (2018, "Santurkar et al.", "How Does Batch Normalization Help Optimization?", "NeurIPS 2018", [7, 22], "https://arxiv.org/abs/1805.11604"),
    (1997, "Hochreiter & Schmidhuber", "Long Short-Term Memory", "Neural Computation 9(8), 1735–1780", [9], ""),
    (2014, "Cho et al.", "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation", "EMNLP 2014", [9, 52], "https://arxiv.org/abs/1406.1078"),
    (2014, "Sutskever, Vinyals & Le", "Sequence to Sequence Learning with Neural Networks", "NeurIPS 2014", [9, 52], "https://arxiv.org/abs/1409.3215"),
    (2015, "Bahdanau, Cho & Bengio", "Neural Machine Translation by Jointly Learning to Align and Translate", "ICLR 2015", [10, 52], "https://arxiv.org/abs/1409.0473"),
    (2015, "Luong, Pham & Manning", "Effective Approaches to Attention-based Neural Machine Translation", "EMNLP 2015", [10, 52], "https://arxiv.org/abs/1508.04025"),
    (2016, "Ba, Kiros & Hinton", "Layer Normalization", "arXiv preprint", [11], "https://arxiv.org/abs/1607.06450"),
    (2017, "Vaswani et al.", "Attention Is All You Need", "NeurIPS 2017", [10, 11], "https://arxiv.org/abs/1706.03762"),
    (2019, "Dai et al.", "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", "ACL 2019", [11, 40], "https://arxiv.org/abs/1901.02860"),
    (2021, "Shazeer", "Fast Transformer Decoding: One Write-Head is All You Need", "arXiv preprint", [11, 38], "https://arxiv.org/abs/1911.02150"),
    (2020, "Beltagy, Peters & Cohan", "Longformer: The Long-Document Transformer", "arXiv preprint", [11, 40, 42], "https://arxiv.org/abs/2004.05150"),
    (2020, "Wang et al.", "Linformer: Self-Attention with Linear Complexity", "arXiv preprint", [11, 40], "https://arxiv.org/abs/2006.04768"),
    (2020, "Choromanski et al.", "Rethinking Attention with Performers", "ICLR 2021", [11, 40], "https://arxiv.org/abs/2009.14794"),
    (2021, "Su et al.", "RoFormer: Enhanced Transformer with Rotary Position Embedding", "Neurocomputing 2024", [11], "https://arxiv.org/abs/2104.09864"),
    (2021, "Gu, Goel & Ré", "Efficiently Modeling Long Sequences with Structured State Spaces", "ICLR 2022", [12, 40], "https://arxiv.org/abs/2111.00396"),
    (2022, "Dao et al.", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", "NeurIPS 2022", [11, 32, 38], "https://arxiv.org/abs/2205.14135"),
    (2023, "Dao", "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", "ICLR 2024", [11, 32], "https://arxiv.org/abs/2307.08691"),
    (2023, "Gu & Dao", "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "arXiv preprint", [12, 40], "https://arxiv.org/abs/2312.00752"),
    (2023, "Sun et al.", "Retentive Network: A Successor to Transformer for Large Language Models", "arXiv preprint", [12, 40], "https://arxiv.org/abs/2307.08621"),
    (2023, "Peng et al.", "RWKV: Reinventing RNNs for the Transformer Era", "EMNLP 2023 Findings", [12, 40], "https://arxiv.org/abs/2305.13048"),
    (2023, "Poli et al.", "Hyena Hierarchy: Towards Larger Convolutional Language Models", "ICML 2023", [12, 40], "https://arxiv.org/abs/2302.10866"),
    (2023, "Ainslie et al.", "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", "EMNLP 2023", [11, 38], "https://arxiv.org/abs/2305.13245"),
    (1964, "Polyak", "Some methods of speeding up the convergence of iteration methods", "USSR Computational Mathematics and Mathematical Physics 4(5), 1–17", [13, 19], ""),
    (2011, "Duchi, Hazan & Singer", "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization", "JMLR 12, 2121–2159", [13, 19], ""),
    (2013, "Sutskever et al.", "On the importance of initialization and momentum in deep learning", "ICML 2013", [13], ""),
    (2015, "Martens & Grosse", "Optimizing Neural Networks with Kronecker-factored Approximate Curvature", "ICML 2015", [13, 19], "https://arxiv.org/abs/1503.05671"),
    (2017, "Goyal et al.", "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", "arXiv preprint", [14, 33], "https://arxiv.org/abs/1706.02677"),
    (2018, "Goyal et al.", "Large Batch Training of Convolutional Networks", "arXiv preprint", [13, 33], "https://arxiv.org/abs/1708.03888"),
    (2019, "You et al.", "Large Batch Optimization for Deep Learning: Training BERT in 76 minutes", "ICLR 2020", [13, 33], "https://arxiv.org/abs/1904.00962"),
    (2009, "Williams, Waterman & Patterson", "Roofline: An Insightful Visual Performance Model for Multicore Architectures", "Communications of the ACM 52(4)", [14, 32], ""),
    (2017, "Jouppi et al.", "In-Datacenter Performance Analysis of a Tensor Processing Unit", "ISCA 2017", [32], "https://arxiv.org/abs/1704.04760"),
    (2018, "Sergeev & Del Balso", "Horovod: fast and easy distributed deep learning in TensorFlow", "arXiv preprint", [14, 33], "https://arxiv.org/abs/1802.05799"),
    (2016, "Abadi et al.", "TensorFlow: A System for Large-Scale Machine Learning", "OSDI 2016", [5, 15], "https://arxiv.org/abs/1605.08695"),
    (2018, "Chen et al.", "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning", "OSDI 2018", [15, 32], "https://arxiv.org/abs/1802.04799"),
    (2019, "Paszke et al.", "PyTorch: An Imperative Style, High-Performance Deep Learning Library", "NeurIPS 2019", [5, 15], "https://arxiv.org/abs/1912.01703"),
    (2011, "Bergstra et al.", "Algorithms for Hyper-Parameter Optimization", "NeurIPS 2011", [16], ""),
    (2012, "Snoek, Larochelle & Adams", "Practical Bayesian Optimization of Machine Learning Algorithms", "NeurIPS 2012", [16], "https://arxiv.org/abs/1206.2944"),
    (2013, "Bergstra, Yamins & Cox", "Making a Science of Model Search: Hyperparameter Optimization in Hundreds of Dimensions for Vision Architectures", "ICML 2013", [16], "https://arxiv.org/abs/1209.5111"),
    (2017, "Li et al.", "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization", "JMLR 18, 1–52", [16], "https://arxiv.org/abs/1603.06560"),
    (2019, "Akiba et al.", "Optuna: A Next-generation Hyperparameter Optimization Framework", "KDD 2019", [16], "https://arxiv.org/abs/1907.10902"),
    (1997, "Golub & Van Loan", "Matrix Computations (3rd ed.)", "Johns Hopkins University Press", [17], ""),
    (1995, "Vapnik", "The Nature of Statistical Learning Theory", "Springer", [3, 22], ""),
    (1996, "Olshausen & Field", "Emergence of simple-cell receptive field properties by learning a sparse code for natural images", "Nature 381, 607–609", [21, 47], "https://doi.org/10.1038/381607a0"),
    (2016, "Zhang et al.", "Understanding deep learning requires rethinking generalization", "ICLR 2017", [22], "https://arxiv.org/abs/1611.03530"),
    (2017, "Keskar et al.", "On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima", "ICLR 2017", [13, 22], "https://arxiv.org/abs/1609.04836"),
    (2017, "Dinh et al.", "Sharp Minima Can Generalize For Deep Nets", "ICML 2017", [22], "https://arxiv.org/abs/1703.04933"),
    (2017, "Lu et al.", "The Expressive Power of Neural Networks: A View from the Width", "NeurIPS 2017", [22], "https://arxiv.org/abs/1709.02540"),
    (2018, "Jacot, Gabriel & Hongler", "Neural Tangent Kernel: Convergence and Generalization in Neural Networks", "NeurIPS 2018", [22], "https://arxiv.org/abs/1806.07572"),
    (2019, "Li et al.", "Visualizing the Loss Landscape of Neural Nets", "NeurIPS 2019", [22], "https://arxiv.org/abs/1712.09913"),
    (2018, "Du et al.", "Gradient Descent Finds Global Minima of Deep Neural Networks", "ICML 2019", [19, 22], "https://arxiv.org/abs/1711.10456"),
    (2019, "Nakkiran et al.", "Deep Double Descent: Where Bigger Models and More Data Hurt", "ICLR 2020", [22], "https://arxiv.org/abs/1912.02292"),
    (1989, "Rabiner", "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition", "Proceedings of the IEEE 77(2), 257–286", [9, 23, 70], ""),
    (2001, "Lafferty, McCallum & Pereira", "Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data", "ICML 2001", [23, 53], ""),
    (2006, "Rasmussen & Williams", "Gaussian Processes for Machine Learning", "MIT Press", [24], ""),
    (2012, "Damianou & Lawrence", "Deep Gaussian Processes", "AISTATS 2013", [24], "https://arxiv.org/abs/1211.0358"),
    (2016, "Gal & Ghahramani", "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning", "ICML 2016", [25], "https://arxiv.org/abs/1506.02142"),
    (2016, "Amodei et al.", "Concrete Problems in AI Safety", "arXiv preprint", [25, 45], "https://arxiv.org/abs/1606.06565"),
    (2017, "Guo et al.", "On Calibration of Modern Neural Networks", "ICML 2017", [25], "https://arxiv.org/abs/1706.04599"),
    (2017, "Lakshminarayanan, Pritzel & Blundell", "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", "NeurIPS 2017", [25], "https://arxiv.org/abs/1612.01474"),
    (2021, "Angelopoulos & Bates", "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification", "arXiv preprint", [25], "https://arxiv.org/abs/2107.07511"),
    (1998, "Sutton & Barto", "Reinforcement Learning: An Introduction", "MIT Press", [26, 27], ""),
    (2013, "Mnih et al.", "Playing Atari with Deep Reinforcement Learning", "arXiv preprint", [27], "https://arxiv.org/abs/1312.5602"),
    (2015, "Lillicrap et al.", "Continuous control with deep reinforcement learning", "ICLR 2016", [27], "https://arxiv.org/abs/1509.02971"),
    (2015, "Mnih et al.", "Human-level control through deep reinforcement learning", "Nature 518, 529–533", [27], "https://doi.org/10.1038/nature14236"),
    (2015, "Schulman et al.", "Trust Region Policy Optimization", "ICML 2015", [27, 35], "https://arxiv.org/abs/1502.05477"),
    (2015, "Van Hasselt, Guez & Silver", "Deep Reinforcement Learning with Double Q-learning", "AAAI 2016", [27], "https://arxiv.org/abs/1509.06461"),
    (2016, "Mnih et al.", "Asynchronous Methods for Deep Reinforcement Learning", "ICML 2016", [27, 35], "https://arxiv.org/abs/1602.01783"),
    (2016, "Schaul et al.", "Prioritized Experience Replay", "ICLR 2016", [27], "https://arxiv.org/abs/1511.05952"),
    (2016, "Wang et al.", "Dueling Network Architectures for Deep Reinforcement Learning", "ICML 2016", [27], "https://arxiv.org/abs/1511.06581"),
    (2017, "Schulman et al.", "Proximal Policy Optimization Algorithms", "arXiv preprint", [27, 35], "https://arxiv.org/abs/1707.06347"),
    (2018, "Haarnoja et al.", "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", "ICML 2018", [27], "https://arxiv.org/abs/1801.01290"),
    (2018, "Devlin et al.", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "NAACL 2019", [28, 29, 31], "https://arxiv.org/abs/1810.04805"),
    (2018, "Howard & Ruder", "Universal Language Model Fine-tuning for Text Classification", "ACL 2018", [28, 34, 49], "https://arxiv.org/abs/1801.06146"),
    (2018, "Radford et al.", "Improving Language Understanding by Generative Pre-Training", "OpenAI technical report", [28, 31], ""),
    (2019, "Radford et al.", "Language Models are Unsupervised Multitask Learners", "OpenAI technical report", [28, 31], ""),
    (2019, "Liu et al.", "RoBERTa: A Robustly Optimized BERT Pretraining Approach", "arXiv preprint", [31], "https://arxiv.org/abs/1907.11692"),
    (2019, "Lan et al.", "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", "ICLR 2020", [31, 37], "https://arxiv.org/abs/1909.11942"),
    (2019, "Yang et al.", "XLNet: Generalized Autoregressive Pretraining for Language Understanding", "NeurIPS 2019", [31], "https://arxiv.org/abs/1906.08237"),
    (2019, "Lewis et al.", "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension", "ACL 2020", [31], "https://arxiv.org/abs/1910.13461"),
    (2019, "Raffel et al.", "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "JMLR 21, 1–67", [28, 31], "https://arxiv.org/abs/1910.10683"),
    (2020, "Brown et al.", "Language Models are Few-Shot Learners", "NeurIPS 2020", [28, 31, 50], "https://arxiv.org/abs/2005.14165"),
    (2020, "Clark et al.", "ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators", "ICLR 2020", [31], "https://arxiv.org/abs/2003.10555"),
    (2020, "He et al.", "DeBERTa: Decoding-enhanced BERT with Disentangled Attention", "ICLR 2021", [31], "https://arxiv.org/abs/2006.03654"),
    (2020, "Kaplan et al.", "Scaling Laws for Neural Language Models", "arXiv preprint", [31], "https://arxiv.org/abs/2001.08361"),
    (2021, "Rae et al.", "Scaling Language Models: Methods, Analysis & Insights from Training Gopher", "arXiv preprint", [31], "https://arxiv.org/abs/2112.11446"),
    (2021, "Gao et al.", "The Pile: An 800GB Dataset of Diverse Text for Language Modeling", "arXiv preprint", [30], "https://arxiv.org/abs/2101.00027"),
    (2021, "Lee et al.", "Deduplicating Training Data Makes Language Models Better", "ACL 2022", [30], "https://arxiv.org/abs/2107.06499"),
    (2022, "Hoffmann et al.", "Training Compute-Optimal Large Language Models", "NeurIPS 2022", [31], "https://arxiv.org/abs/2203.15556"),
    (2022, "Chowdhery et al.", "PaLM: Scaling Language Modeling with Pathways", "JMLR 24", [31], "https://arxiv.org/abs/2204.02311"),
    (2022, "Tay et al.", "UL2: Unifying Language Learning Paradigms", "ICLR 2023", [31], "https://arxiv.org/abs/2205.05131"),
    (2022, "Schuhmann et al.", "LAION-5B: An open large-scale dataset for training next generation image-text models", "NeurIPS 2022 Datasets", [30], "https://arxiv.org/abs/2210.08402"),
    (2023, "Touvron et al.", "LLaMA: Open and Efficient Foundation Language Models", "arXiv preprint", [28, 31], "https://arxiv.org/abs/2302.13971"),
    (2023, "OpenAI", "GPT-4 Technical Report", "arXiv preprint", [28], "https://arxiv.org/abs/2303.08774"),
    (2023, "Gadre et al.", "DataComp: In search of the next generation of multimodal datasets", "NeurIPS 2023 Datasets", [30], "https://arxiv.org/abs/2304.14108"),
    (2023, "Penedo et al.", "The RefinedWeb Dataset for Falcon LLM", "NeurIPS 2023", [30], "https://arxiv.org/abs/2306.01116"),
    (2023, "Li et al.", "Textbooks Are All You Need", "arXiv preprint", [30, 46], "https://arxiv.org/abs/2306.11644"),
    (2023, "Touvron et al.", "Llama 2: Open Foundation and Fine-Tuned Chat Models", "arXiv preprint", [28, 35], "https://arxiv.org/abs/2307.09288"),
    (2023, "Bai et al.", "Qwen Technical Report", "arXiv preprint", [28], "https://arxiv.org/abs/2309.16609"),
    (2023, "Jiang et al.", "Mistral 7B", "arXiv preprint", [28, 40], "https://arxiv.org/abs/2310.06825"),
    (2024, "DeepSeek-AI", "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism", "arXiv preprint", [31], "https://arxiv.org/abs/2401.02954"),
    (2024, "Gemma Team", "Gemma: Open Models Based on Gemini Research and Technology", "arXiv preprint", [28], "https://arxiv.org/abs/2403.08295"),
    (2024, "Penedo et al.", "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale", "NeurIPS 2024 Datasets", [30], "https://arxiv.org/abs/2406.17557"),
    (2024, "Dubey et al.", "The Llama 3 Herd of Models", "arXiv preprint", [28, 31], "https://arxiv.org/abs/2407.21783"),
    (2025, "DeepSeek-AI", "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", "arXiv preprint", [28, 46], "https://arxiv.org/abs/2501.12948"),
    (2013, "Mikolov et al.", "Efficient Estimation of Word Representations in Vector Space", "ICLR 2013 Workshop", [29], "https://arxiv.org/abs/1301.3781"),
    (2013, "Mikolov et al.", "Distributed Representations of Words and Phrases and their Compositionality", "NeurIPS 2013", [29], "https://arxiv.org/abs/1310.4546"),
    (2014, "Pennington, Socher & Manning", "GloVe: Global Vectors for Word Representation", "EMNLP 2014", [29], ""),
    (2017, "Johnson, Douze & Jégou", "Billion-scale similarity search with GPUs", "IEEE Transactions on Big Data 2019", [29], "https://arxiv.org/abs/1702.08734"),
    (2017, "Bojanowski et al.", "Enriching Word Vectors with Subword Information", "TACL 5, 135–146", [29], "https://arxiv.org/abs/1607.04606"),
    (2018, "Peters et al.", "Deep contextualized word representations", "NAACL 2018", [29], "https://arxiv.org/abs/1802.05365"),
    (2019, "Reimers & Gurevych", "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "EMNLP 2019", [29], "https://arxiv.org/abs/1908.10084"),
    (2020, "Karpukhin et al.", "Dense Passage Retrieval for Open-Domain Question Answering", "EMNLP 2020", [29, 42], "https://arxiv.org/abs/2004.04906"),
    (2020, "Khattab & Zaharia", "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT", "SIGIR 2020", [29, 42], "https://arxiv.org/abs/2004.12832"),
    (2021, "Thakur et al.", "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", "NeurIPS 2021 Datasets", [29], "https://arxiv.org/abs/2104.08663"),
    (2022, "Muennighoff et al.", "MTEB: Massive Text Embedding Benchmark", "EACL 2023", [29], "https://arxiv.org/abs/2210.07316"),
    (2018, "Huang et al.", "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism", "NeurIPS 2019", [33], "https://arxiv.org/abs/1811.06965"),
    (2018, "Jia et al.", "Beyond Data and Model Parallelism for Deep Neural Networks", "SysML 2019", [33], "https://arxiv.org/abs/1807.03765"),
    (2019, "Shoeybi et al.", "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", "arXiv preprint", [33], "https://arxiv.org/abs/1909.08053"),
    (2019, "Rajbhandari et al.", "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", "SC 2020", [33], "https://arxiv.org/abs/1910.02054"),
    (2020, "Lepikhin et al.", "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding", "ICLR 2021", [33, 40], "https://arxiv.org/abs/2006.16668"),
    (2021, "Fedus, Zoph & Shazeer", "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", "JMLR 23", [33, 40], "https://arxiv.org/abs/2101.03961"),
    (2021, "Ren et al.", "ZeRO-Offload: Democratizing Billion-Scale Model Training", "USENIX ATC 2021", [33], "https://arxiv.org/abs/2101.06840"),
    (2021, "Rajbhandari et al.", "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning", "SC 2021", [33], "https://arxiv.org/abs/2104.07857"),
    (2021, "Narayanan et al.", "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", "SC 2021", [33], "https://arxiv.org/abs/2104.04473"),
    (2022, "Zheng et al.", "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning", "OSDI 2022", [33], "https://arxiv.org/abs/2201.12023"),
    (2022, "Barham et al.", "Pathways: Asynchronous Distributed Dataflow for ML", "MLSys 2022", [33], "https://arxiv.org/abs/2203.12533"),
    (2023, "Zhao et al.", "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel", "VLDB 2023", [33], "https://arxiv.org/abs/2304.11277"),
    (2024, "Jiang et al.", "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs", "NSDI 2024", [33], "https://arxiv.org/abs/2402.15627"),
    (2019, "Houlsby et al.", "Parameter-Efficient Transfer Learning for NLP", "ICML 2019", [34], "https://arxiv.org/abs/1902.00751"),
    (2021, "Li & Liang", "Prefix-Tuning: Optimizing Continuous Prompts for Generation", "ACL 2021", [34], "https://arxiv.org/abs/2101.00190"),
    (2021, "Lester, Al-Rfou & Constant", "The Power of Scale for Parameter-Efficient Prompt Tuning", "EMNLP 2021", [34], "https://arxiv.org/abs/2104.08691"),
    (2021, "Hu et al.", "LoRA: Low-Rank Adaptation of Large Language Models", "ICLR 2022", [34], "https://arxiv.org/abs/2106.09685"),
    (2021, "Zaken, Goldberg & Ravfogel", "BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models", "ACL 2022", [34], "https://arxiv.org/abs/2106.10199"),
    (2021, "Liu et al.", "P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks", "ACL 2022", [34], "https://arxiv.org/abs/2110.07602"),
    (2022, "Liu et al.", "Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning", "NeurIPS 2022", [34], "https://arxiv.org/abs/2205.05638"),
    (2023, "Dettmers et al.", "QLoRA: Efficient Finetuning of Quantized LLMs", "NeurIPS 2023", [34, 37], "https://arxiv.org/abs/2305.14314"),
    (2017, "Christiano et al.", "Deep reinforcement learning from human preferences", "NeurIPS 2017", [35], "https://arxiv.org/abs/1706.03741"),
    (2019, "Ziegler et al.", "Fine-Tuning Language Models from Human Preferences", "arXiv preprint", [35], "https://arxiv.org/abs/1909.08593"),
    (2022, "Ouyang et al.", "Training language models to follow instructions with human feedback", "NeurIPS 2022", [35], "https://arxiv.org/abs/2203.02155"),
    (2022, "Skalse et al.", "Defining and Characterizing Reward Hacking", "NeurIPS 2022", [35], "https://arxiv.org/abs/2209.13085"),
    (2022, "Bai et al.", "Constitutional AI: Harmlessness from AI Feedback", "arXiv preprint", [35, 45], "https://arxiv.org/abs/2212.08073"),
    (2023, "Rafailov et al.", "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", "NeurIPS 2023", [35], "https://arxiv.org/abs/2305.18290"),
    (2023, "Zhao et al.", "SLiC-HF: Sequence Likelihood Calibration with Human Feedback", "arXiv preprint", [35], "https://arxiv.org/abs/2305.10425"),
    (2023, "Azar et al.", "A General Theoretical Paradigm to Understand Learning from Human Preferences", "AISTATS 2024", [35], "https://arxiv.org/abs/2310.12036"),
    (2024, "Ethayarajh et al.", "KTO: Model Alignment as Prospect Theoretic Optimization", "arXiv preprint", [35], "https://arxiv.org/abs/2402.01306"),
    (2024, "Hong, Lee & Thorne", "ORPO: Monolithic Preference Optimization without Reference Model", "EMNLP 2024", [35], "https://arxiv.org/abs/2403.07691"),
    (2024, "DeepSeek-AI", "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", "arXiv preprint", [35, 46], "https://arxiv.org/abs/2402.03300"),
    (2015, "Hinton, Vinyals & Dean", "Distilling the Knowledge in a Neural Network", "arXiv preprint", [36], "https://arxiv.org/abs/1503.02531"),
    (2016, "Kim & Rush", "Sequence-Level Knowledge Distillation", "EMNLP 2016", [36, 52], "https://arxiv.org/abs/1606.07947"),
    (2019, "Jiao et al.", "TinyBERT: Distilling BERT for Natural Language Understanding", "EMNLP 2020 Findings", [36], "https://arxiv.org/abs/1909.10351"),
    (2019, "Sanh et al.", "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", "arXiv preprint", [36], "https://arxiv.org/abs/1910.01108"),
    (2015, "Han et al.", "Learning both Weights and Connections for Efficient Neural Networks", "NeurIPS 2015", [37], "https://arxiv.org/abs/1506.02626"),
    (2015, "Han, Mao & Dally", "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding", "ICLR 2016", [37], "https://arxiv.org/abs/1510.00149"),
    (2016, "Li et al.", "Pruning Filters for Efficient ConvNets", "ICLR 2017", [37], "https://arxiv.org/abs/1608.08710"),
    (2017, "Jacob et al.", "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", "CVPR 2018", [37], "https://arxiv.org/abs/1712.05877"),
    (2018, "Frankle & Carbin", "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks", "ICLR 2019", [37], "https://arxiv.org/abs/1803.03635"),
    (2018, "Liu et al.", "Rethinking the Value of Network Pruning", "ICLR 2019", [37], "https://arxiv.org/abs/1810.05270"),
    (2022, "Dettmers et al.", "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", "NeurIPS 2022", [37], "https://arxiv.org/abs/2208.07339"),
    (2022, "Frantar et al.", "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", "ICLR 2023", [37], "https://arxiv.org/abs/2210.17323"),
    (2022, "Xiao et al.", "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", "ICML 2023", [37], "https://arxiv.org/abs/2211.10438"),
    (2023, "Frantar & Alistarh", "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot", "ICML 2023", [37], "https://arxiv.org/abs/2301.07041"),
    (2023, "Lin et al.", "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", "MLSys 2024", [37], "https://arxiv.org/abs/2306.00978"),
    (2024, "Ma et al.", "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits", "arXiv preprint", [37], "https://arxiv.org/abs/2402.17764"),
    (2022, "Leviathan, Kalman & Matias", "Fast Inference from Transformers via Speculative Decoding", "ICML 2023", [38], "https://arxiv.org/abs/2211.17192"),
    (2023, "Chen et al.", "Accelerating Large Language Model Decoding with Speculative Sampling", "arXiv preprint", [38], "https://arxiv.org/abs/2302.01318"),
    (2023, "Cai et al.", "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads", "ICML 2024", [38], "https://arxiv.org/abs/2401.10774"),
    (2024, "Li et al.", "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty", "ICML 2024", [38], "https://arxiv.org/abs/2401.15077"),
    (2023, "Kwon et al.", "Efficient Memory Management for Large Language Model Serving with PagedAttention", "SOSP 2023", [38, 39], "https://arxiv.org/abs/2309.06180"),
    (2023, "Zheng et al.", "SGLang: Efficient Execution of Structured Language Model Programs", "NeurIPS 2024", [39], "https://arxiv.org/abs/2312.07104"),
    (2023, "Patel et al.", "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", "ISCA 2024", [39], "https://arxiv.org/abs/2311.18677"),
    (2024, "Zhong et al.", "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", "OSDI 2024", [39], "https://arxiv.org/abs/2401.09670"),
    (2024, "Agrawal et al.", "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", "OSDI 2024", [39], "https://arxiv.org/abs/2403.02310"),
    (2018, "Dehghani et al.", "Universal Transformers", "ICLR 2019", [40], "https://arxiv.org/abs/1807.03819"),
    (2019, "Bai, Kolter & Koltun", "Deep Equilibrium Models", "NeurIPS 2019", [40, 60], "https://arxiv.org/abs/1909.01377"),
    (2021, "Jaegle et al.", "Perceiver: General Perception with Iterative Attention", "ICML 2021", [40, 72], "https://arxiv.org/abs/2103.03206"),
    (2024, "Jiang et al.", "Mixtral of Experts", "arXiv preprint", [40], "https://arxiv.org/abs/2401.04088"),
    (2024, "Dai et al.", "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models", "ACL 2024", [40], "https://arxiv.org/abs/2401.06066"),
    (2024, "DeepSeek-AI", "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", "arXiv preprint", [40], "https://arxiv.org/abs/2405.04434"),
    (2024, "DeepSeek-AI", "DeepSeek-V3 Technical Report", "arXiv preprint", [40], "https://arxiv.org/abs/2412.19437"),
    (2021, "Nakano et al.", "WebGPT: Browser-assisted question-answering with human feedback", "arXiv preprint", [41, 44], "https://arxiv.org/abs/2112.09332"),
    (2022, "Karpas et al.", "MRKL Systems: A modular, neuro-symbolic architecture that combines large language models, external knowledge sources and discrete reasoning", "arXiv preprint", [41], "https://arxiv.org/abs/2205.00445"),
    (2022, "Yao et al.", "ReAct: Synergizing Reasoning and Acting in Language Models", "ICLR 2023", [41], "https://arxiv.org/abs/2210.03629"),
    (2023, "Schick et al.", "Toolformer: Language Models Can Teach Themselves to Use Tools", "NeurIPS 2023", [41], "https://arxiv.org/abs/2302.04761"),
    (2023, "Shinn et al.", "Reflexion: Language Agents with Verbal Reinforcement Learning", "NeurIPS 2023", [41, 44], "https://arxiv.org/abs/2303.11366"),
    (2023, "Park et al.", "Generative Agents: Interactive Simulacra of Human Behavior", "UIST 2023", [41, 42, 43], "https://arxiv.org/abs/2304.03442"),
    (2023, "Patil et al.", "Gorilla: Large Language Model Connected with Massive APIs", "NeurIPS 2024", [41], "https://arxiv.org/abs/2305.15334"),
    (2023, "Wang et al.", "Voyager: An Open-Ended Embodied Agent with Large Language Models", "TMLR 2024", [41, 44, 79], "https://arxiv.org/abs/2305.16291"),
    (2023, "Qin et al.", "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs", "ICLR 2024", [41], "https://arxiv.org/abs/2307.16789"),
    (2024, "Yang et al.", "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering", "NeurIPS 2024", [41, 45], "https://arxiv.org/abs/2405.15793"),
    (2020, "Lewis et al.", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "NeurIPS 2020", [42], "https://arxiv.org/abs/2005.11401"),
    (2020, "Guu et al.", "REALM: Retrieval-Augmented Language Model Pre-Training", "ICML 2020", [42], "https://arxiv.org/abs/2002.08909"),
    (2020, "Izacard & Grave", "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering", "EACL 2021", [42], "https://arxiv.org/abs/2007.01282"),
    (2021, "Borgeaud et al.", "Improving Language Models by Retrieving from Trillions of Tokens", "ICML 2022", [42], "https://arxiv.org/abs/2112.04426"),
    (2022, "Wu et al.", "Memorizing Transformers", "ICLR 2022", [42], "https://arxiv.org/abs/2203.08913"),
    (2023, "Liu et al.", "Lost in the Middle: How Language Models Use Long Contexts", "TACL 2024", [42], "https://arxiv.org/abs/2307.03172"),
    (2023, "Packer et al.", "MemGPT: Towards LLMs as Operating Systems", "arXiv preprint", [42], "https://arxiv.org/abs/2310.08560"),
    (2023, "Asai et al.", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", "ICLR 2024", [42], "https://arxiv.org/abs/2310.11511"),
    (2024, "Sarthi et al.", "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval", "ICLR 2024", [42], "https://arxiv.org/abs/2401.18059"),
    (2024, "Edge et al.", "From Local to Global: A Graph RAG Approach to Query-Focused Summarization", "arXiv preprint", [42], "https://arxiv.org/abs/2404.16130"),
    (2023, "Li et al.", "CAMEL: Communicative Agents for Mind Exploration of Large Language Model Society", "NeurIPS 2023", [43], "https://arxiv.org/abs/2303.17760"),
    (2023, "Du et al.", "Improving Factuality and Reasoning in Language Models through Multiagent Debate", "ICML 2024", [43], "https://arxiv.org/abs/2305.14325"),
    (2023, "Qian et al.", "ChatDev: Communicative Agents for Software Development", "ACL 2024", [43], "https://arxiv.org/abs/2307.07924"),
    (2023, "Wu et al.", "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation", "arXiv preprint", [43], "https://arxiv.org/abs/2308.08155"),
    (2023, "Hong et al.", "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework", "ICLR 2024", [43], "https://arxiv.org/abs/2308.00352"),
    (2022, "Wei et al.", "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "NeurIPS 2022", [46], "https://arxiv.org/abs/2201.11903"),
    (2022, "Wang et al.", "Self-Consistency Improves Chain of Thought Reasoning in Language Models", "ICLR 2023", [46], "https://arxiv.org/abs/2203.11171"),
    (2023, "Yao et al.", "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", "NeurIPS 2023", [44, 46], "https://arxiv.org/abs/2305.10601"),
    (2020, "Polu & Sutskever", "Generative Language Modeling for Automated Theorem Proving", "arXiv preprint", [46], "https://arxiv.org/abs/2009.03393"),
    (2021, "Zheng, Han & Polu", "MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics", "ICLR 2022", [46], "https://arxiv.org/abs/2109.00187"),
    (2023, "Polu et al.", "Draft, Sketch, and Prove: Guiding Formal Theorem Provers with Informal Proofs", "ICLR 2023", [46], "https://arxiv.org/abs/2210.12283"),
    (2023, "Gao et al.", "PAL: Program-aided Language Models", "ICML 2023", [46], "https://arxiv.org/abs/2211.10435"),
    (2023, "Chen et al.", "Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks", "TMLR 2023", [46], "https://arxiv.org/abs/2211.12588"),
    (2023, "Lightman et al.", "Let's Verify Step by Step", "ICLR 2024", [35, 46], "https://arxiv.org/abs/2305.20050"),
    (2024, "Trinh et al.", "Solving olympiad geometry without human demonstrations", "Nature 625, 476–482", [46], "https://doi.org/10.1038/s41586-023-06747-5"),
    (2024, "Romera-Paredes et al.", "Mathematical discoveries from program search with large language models", "Nature 625, 468–475", [44, 46], "https://doi.org/10.1038/s41586-023-06924-6"),
    (2024, "Ren et al.", "DeepSeek-Prover: Advancing Theorem Proving in LLMs through Large-Scale Synthetic Data", "arXiv preprint", [46], "https://arxiv.org/abs/2405.14333"),
    (2006, "Hinton & Salakhutdinov", "Reducing the Dimensionality of Data with Neural Networks", "Science 313, 504–507", [47], "https://doi.org/10.1126/science.1127647"),
    (2008, "Vincent et al.", "Extracting and Composing Robust Features with Denoising Autoencoders", "ICML 2008", [47], ""),
    (2010, "Vincent et al.", "Stacked Denoising Autoencoders: Learning Useful Representations in a Deep Network with a Local Denoising Criterion", "JMLR 11, 3371–3408", [47], ""),
    (2013, "Makhzani & Frey", "k-Sparse Autoencoders", "ICLR 2014", [47], "https://arxiv.org/abs/1312.5663"),
    (2014, "Kingma & Welling", "Auto-Encoding Variational Bayes", "ICLR 2014", [47, 61], "https://arxiv.org/abs/1312.6114"),
    (2019, "He et al.", "Momentum Contrast for Unsupervised Visual Representation Learning", "CVPR 2020", [48], "https://arxiv.org/abs/1911.05722"),
    (2019, "Berthelot et al.", "MixMatch: A Holistic Approach to Semi-Supervised Learning", "NeurIPS 2019", [48], "https://arxiv.org/abs/1905.02249"),
    (2019, "Xie et al.", "Self-training with Noisy Student improves ImageNet classification", "CVPR 2020", [48], "https://arxiv.org/abs/1911.04252"),
    (2020, "Chen et al.", "A Simple Framework for Contrastive Learning of Visual Representations", "ICML 2020", [48], "https://arxiv.org/abs/2002.05709"),
    (2020, "Grill et al.", "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning", "NeurIPS 2020", [48], "https://arxiv.org/abs/2006.07733"),
    (2020, "Baevski et al.", "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", "NeurIPS 2020", [48, 70], "https://arxiv.org/abs/2006.11477"),
    (2020, "Sohn et al.", "FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence", "NeurIPS 2020", [48], "https://arxiv.org/abs/2001.07685"),
    (2021, "Chen & He", "Exploring Simple Siamese Representation Learning", "CVPR 2021", [48], "https://arxiv.org/abs/2011.10566"),
    (2021, "Zbontar et al.", "Barlow Twins: Self-Supervised Learning via Redundancy Reduction", "ICML 2021", [48], "https://arxiv.org/abs/2103.03230"),
    (2021, "Caron et al.", "Emerging Properties in Self-Supervised Vision Transformers", "ICCV 2021", [48], "https://arxiv.org/abs/2104.14294"),
    (2021, "Bao et al.", "BEiT: BERT Pre-Training of Image Transformers", "ICLR 2022", [48], "https://arxiv.org/abs/2106.08254"),
    (2021, "Hsu et al.", "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units", "IEEE/ACM TASLP 2021", [48, 70], "https://arxiv.org/abs/2106.07447"),
    (2021, "He et al.", "Masked Autoencoders Are Scalable Vision Learners", "CVPR 2022", [48], "https://arxiv.org/abs/2111.06377"),
    (2014, "Ganin & Lempitsky", "Unsupervised Domain Adaptation by Backpropagation", "ICML 2015", [49], "https://arxiv.org/abs/1409.7495"),
    (2014, "Yosinski et al.", "How transferable are features in deep neural networks?", "NeurIPS 2014", [49], "https://arxiv.org/abs/1411.1792"),
    (2016, "Ganin et al.", "Domain-Adversarial Training of Neural Networks", "JMLR 17, 1–35", [49], "https://arxiv.org/abs/1505.07818"),
    (2019, "Arjovsky et al.", "Invariant Risk Minimization", "arXiv preprint", [49], "https://arxiv.org/abs/1907.02893"),
    (2020, "Goyal et al.", "Test-Time Training with Self-Supervision for Generalization under Distribution Shifts", "ICML 2020", [49], "https://arxiv.org/abs/1909.13231"),
    (2020, "Gulrajani & Lopez-Paz", "In Search of Lost Domain Generalization", "ICLR 2021", [49], "https://arxiv.org/abs/2007.01434"),
    (2016, "Andrychowicz et al.", "Learning to learn by gradient descent by gradient descent", "NeurIPS 2016", [50], "https://arxiv.org/abs/1606.04474"),
    (2016, "Santoro et al.", "Meta-Learning with Memory-Augmented Neural Networks", "ICML 2016", [50], "https://arxiv.org/abs/1605.06065"),
    (2016, "Vinyals et al.", "Matching Networks for One Shot Learning", "NeurIPS 2016", [50], "https://arxiv.org/abs/1606.04080"),
    (2017, "Finn, Abbeel & Levine", "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks", "ICML 2017", [50], "https://arxiv.org/abs/1703.03400"),
    (2017, "Snell, Swersky & Zemel", "Prototypical Networks for Few-shot Learning", "NeurIPS 2017", [50], "https://arxiv.org/abs/1703.05175"),
    (2018, "Nichol, Achiam & Schulman", "On First-Order Meta-Learning Algorithms", "arXiv preprint", [50], "https://arxiv.org/abs/1803.02999"),
    (2013, "Goodfellow et al.", "An Empirical Investigation of Catastrophic Forgetting in Gradient-Based Neural Networks", "ICLR 2014", [51], "https://arxiv.org/abs/1312.6211"),
    (2016, "Kirkpatrick et al.", "Overcoming catastrophic forgetting in neural networks", "PNAS 114(13), 3521–3526", [51], "https://arxiv.org/abs/1612.00796"),
    (2016, "Li & Hoiem", "Learning without Forgetting", "ECCV 2016", [51], "https://arxiv.org/abs/1606.09282"),
    (2016, "Rusu et al.", "Progressive Neural Networks", "arXiv preprint", [51], "https://arxiv.org/abs/1606.04671"),
    (2017, "Lopez-Paz & Ranzato", "Gradient Episodic Memory for Continual Learning", "NeurIPS 2017", [51], "https://arxiv.org/abs/1706.08840"),
    (2017, "Shin et al.", "Continual Learning with Deep Generative Replay", "NeurIPS 2017", [51], "https://arxiv.org/abs/1705.08690"),
    (2019, "Rolnick et al.", "Experience Replay for Continual Learning", "NeurIPS 2019", [51], "https://arxiv.org/abs/1811.11682"),
    (2023, "Eldan & Russinovich", "Who's Harry Potter? Approximate Unlearning in LLMs", "arXiv preprint", [51], "https://arxiv.org/abs/2310.02238"),
    (2024, "Maini et al.", "TOFU: A Task of Fictitious Unlearning for LLMs", "arXiv preprint", [51], "https://arxiv.org/abs/2401.06121"),
    (2015, "Huang, Xu & Yu", "Bidirectional LSTM-CRF Models for Sequence Tagging", "arXiv preprint", [9, 53], "https://arxiv.org/abs/1508.01991"),
    (2015, "Sennrich, Haddow & Birch", "Improving Neural Machine Translation Models with Monolingual Data", "ACL 2016", [52], "https://arxiv.org/abs/1511.06709"),
    (2016, "Sennrich, Haddow & Birch", "Neural Machine Translation of Rare Words with Subword Units", "ACL 2016", [29, 52], "https://arxiv.org/abs/1508.07909"),
    (2016, "Lample et al.", "Neural Architectures for Named Entity Recognition", "NAACL 2016", [53], "https://arxiv.org/abs/1603.01360"),
    (2016, "Ma & Hovy", "End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF", "ACL 2016", [53], "https://arxiv.org/abs/1603.01354"),
    (2016, "Wu et al.", "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation", "arXiv preprint", [52], "https://arxiv.org/abs/1609.08144"),
    (2016, "Johnson et al.", "Google's Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation", "TACL 2017", [52], "https://arxiv.org/abs/1611.04558"),
    (2017, "Gehring et al.", "Convolutional Sequence to Sequence Learning", "ICML 2017", [9, 52], "https://arxiv.org/abs/1705.03122"),
    (2019, "Conneau & Lample", "Cross-lingual Language Model Pretraining", "NeurIPS 2019", [52], "https://arxiv.org/abs/1901.07291"),
    (2019, "Conneau et al.", "Unsupervised Cross-lingual Representation Learning at Scale", "ACL 2020", [52], "https://arxiv.org/abs/1911.02116"),
    (2020, "Xue et al.", "mT5: A massively multilingual pre-trained text-to-text transformer", "NAACL 2021", [52], "https://arxiv.org/abs/2010.11934"),
    (2019, "Xu et al.", "LayoutLM: Pre-training of Text and Layout for Document Image Understanding", "KDD 2020", [53], "https://arxiv.org/abs/1912.13318"),
    (2021, "Kim et al.", "Donut: Document Understanding Transformer without OCR", "ECCV 2022", [53], "https://arxiv.org/abs/2111.15664"),
    (2022, "Xu et al.", "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking", "ACM MM 2022", [53], "https://arxiv.org/abs/2204.08387"),
    (2014, "Perozzi, Al-Rfou & Skiena", "DeepWalk: Online Learning of Social Representations", "KDD 2014", [54], "https://arxiv.org/abs/1403.6652"),
    (2016, "Grover & Leskovec", "node2vec: Scalable Feature Learning for Networks", "KDD 2016", [54], "https://arxiv.org/abs/1607.00653"),
    (2016, "Kipf & Welling", "Semi-Supervised Classification with Graph Convolutional Networks", "ICLR 2017", [54], "https://arxiv.org/abs/1609.02907"),
    (2017, "Hamilton, Ying & Leskovec", "Inductive Representation Learning on Large Graphs", "NeurIPS 2017", [54], "https://arxiv.org/abs/1706.02216"),
    (2017, "Veličković et al.", "Graph Attention Networks", "ICLR 2018", [54], "https://arxiv.org/abs/1710.10903"),
    (2017, "Gilmer et al.", "Neural Message Passing for Quantum Chemistry", "ICML 2017", [54, 82], "https://arxiv.org/abs/1704.01212"),
    (2018, "Xu et al.", "How Powerful are Graph Neural Networks?", "ICLR 2019", [54], "https://arxiv.org/abs/1810.00826"),
    (2018, "Ying et al.", "Graph Convolutional Neural Networks for Web-Scale Recommender Systems", "KDD 2018", [54, 56], "https://arxiv.org/abs/1806.01973"),
    (2019, "Wang et al.", "Neural Graph Collaborative Filtering", "SIGIR 2019", [56], "https://arxiv.org/abs/1905.08108"),
    (2020, "He et al.", "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation", "SIGIR 2020", [56], "https://arxiv.org/abs/2002.02126"),
    (2021, "Ying et al.", "Do Transformers Really Perform Bad for Graph Representation?", "NeurIPS 2021", [54], "https://arxiv.org/abs/2106.05234"),
    (2016, "Cohen & Welling", "Group Equivariant Convolutional Networks", "ICML 2016", [55], "https://arxiv.org/abs/1602.07576"),
    (2018, "Cohen et al.", "Spherical CNNs", "ICLR 2018", [55], "https://arxiv.org/abs/1801.10130"),
    (2018, "Thomas et al.", "Tensor field networks: Rotation- and translation-equivariant neural networks for 3D point clouds", "arXiv preprint", [55, 82], "https://arxiv.org/abs/1802.08219"),
    (2020, "Fuchs et al.", "SE(3)-Transformers: 3D Roto-Translation Equivariant Attention Networks", "NeurIPS 2020", [55], "https://arxiv.org/abs/2006.10503"),
    (2021, "Bronstein et al.", "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges", "arXiv preprint", [55], "https://arxiv.org/abs/2104.13478"),
    (2021, "Satorras, Hoogeboom & Welling", "E(n) Equivariant Graph Neural Networks", "ICML 2021", [55, 82], "https://arxiv.org/abs/2102.09844"),
    (2009, "Koren, Bell & Volinsky", "Matrix Factorization Techniques for Recommender Systems", "IEEE Computer 42(8), 30–37", [56], ""),
    (2012, "Rendle et al.", "BPR: Bayesian Personalized Ranking from Implicit Feedback", "UAI 2009", [56], "https://arxiv.org/abs/1205.2618"),
    (2016, "Covington, Adams & Sargin", "Deep Neural Networks for YouTube Recommendations", "RecSys 2016", [56], ""),
    (2016, "Cheng et al.", "Wide & Deep Learning for Recommender Systems", "DLRS 2016", [56], "https://arxiv.org/abs/1606.07792"),
    (2017, "Guo et al.", "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction", "IJCAI 2017", [56], "https://arxiv.org/abs/1703.04247"),
    (2017, "Zhou et al.", "Deep Interest Network for Click-Through Rate Prediction", "KDD 2018", [56], "https://arxiv.org/abs/1706.06978"),
    (2018, "Zhou et al.", "Deep Interest Evolution Network for Click-Through Rate Prediction", "AAAI 2019", [56], "https://arxiv.org/abs/1809.03672"),
    (2018, "Kang & McAuley", "Self-Attentive Sequential Recommendation", "ICDM 2018", [56], "https://arxiv.org/abs/1808.09781"),
    (2019, "Sun et al.", "BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer", "CIKM 2019", [56], "https://arxiv.org/abs/1904.09066"),
    (2022, "Geng et al.", "Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5)", "RecSys 2022", [57], "https://arxiv.org/abs/2203.07460"),
    (2023, "Rajput et al.", "Recommender Systems with Generative Retrieval", "NeurIPS 2023", [57], "https://arxiv.org/abs/2305.05065"),
    (2024, "Zhai et al.", "Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations", "ICML 2024", [57], "https://arxiv.org/abs/2402.17152"),
    (2002, "Chawla et al.", "SMOTE: Synthetic Minority Over-sampling Technique", "JAIR 16, 321–357", [58], "https://arxiv.org/abs/1106.1813"),
    (2016, "Chen & Guestrin", "XGBoost: A Scalable Tree Boosting System", "KDD 2016", [58], "https://arxiv.org/abs/1603.02754"),
    (2017, "Lin et al.", "Focal Loss for Dense Object Detection", "ICCV 2017", [58, 67], "https://arxiv.org/abs/1708.02002"),
    (2017, "Ke et al.", "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "NeurIPS 2017", [58], ""),
    (2017, "Prokhorenkova et al.", "CatBoost: unbiased boosting with categorical features", "NeurIPS 2018", [58], "https://arxiv.org/abs/1706.09516"),
    (2019, "Arik & Pfister", "TabNet: Attentive Interpretable Tabular Learning", "AAAI 2021", [58], "https://arxiv.org/abs/1908.07442"),
    (2019, "Cui et al.", "Class-Balanced Loss Based on Effective Number of Samples", "CVPR 2019", [58], "https://arxiv.org/abs/1901.05555"),
    (2021, "Gorishniy et al.", "Revisiting Deep Learning Models for Tabular Data", "NeurIPS 2021", [58], "https://arxiv.org/abs/2106.11959"),
    (2017, "Salinas et al.", "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks", "International Journal of Forecasting 2020", [59], "https://arxiv.org/abs/1704.04110"),
    (2018, "Bai, Kolter & Koltun", "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", "arXiv preprint", [59], "https://arxiv.org/abs/1803.01271"),
    (2019, "Oreshkin et al.", "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting", "ICLR 2020", [59], "https://arxiv.org/abs/1905.10437"),
    (2020, "Zhou et al.", "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting", "AAAI 2021", [59], "https://arxiv.org/abs/2012.07436"),
    (2021, "Wu et al.", "Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting", "NeurIPS 2021", [59], "https://arxiv.org/abs/2106.13008"),
    (2022, "Zhou et al.", "FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting", "ICML 2022", [59], "https://arxiv.org/abs/2201.12740"),
    (2023, "Das et al.", "A Decoder-Only Foundation Model for Time-Series Forecasting", "ICML 2024", [59], "https://arxiv.org/abs/2310.10688"),
    (2023, "Nie et al.", "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers", "ICLR 2023", [59], "https://arxiv.org/abs/2211.14730"),
    (2024, "Goswami et al.", "MOMENT: A Family of Open Time-series Foundation Models", "ICML 2024", [59], "https://arxiv.org/abs/2402.03885"),
    (2024, "Ansari et al.", "Chronos: Learning the Language of Time Series", "TMLR 2024", [59], "https://arxiv.org/abs/2403.07815"),
    (2018, "Chen et al.", "Neural Ordinary Differential Equations", "NeurIPS 2018", [60], "https://arxiv.org/abs/1806.07366"),
    (2018, "Grathwohl et al.", "FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models", "ICLR 2019", [60, 61], "https://arxiv.org/abs/1810.01392"),
    (2019, "Greydanus, Dzamba & Yosinski", "Hamiltonian Neural Networks", "NeurIPS 2019", [60, 76], "https://arxiv.org/abs/1906.01563"),
    (2019, "Rubanova et al.", "Latent Ordinary Differential Equations for Irregularly-Sampled Time Series", "NeurIPS 2019", [59, 60], "https://arxiv.org/abs/1907.03907"),
    (2020, "Song et al.", "Score-Based Generative Modeling through Stochastic Differential Equations", "ICLR 2021", [60, 64], "https://arxiv.org/abs/2011.13456"),
    (2022, "Albergo & Vanden-Eijnden", "Building Normalizing Flows with Stochastic Interpolants", "ICLR 2023", [60], "https://arxiv.org/abs/2209.15571"),
    (2022, "Liu, Gong & Liu", "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", "ICLR 2023", [60, 66], "https://arxiv.org/abs/2209.14577"),
    (2022, "Lipman et al.", "Flow Matching for Generative Modeling", "ICLR 2023", [60, 66], "https://arxiv.org/abs/2210.02747"),
    (1982, "Hopfield", "Neural networks and physical processes with emergent collective computational abilities", "PNAS 79(8), 2554–2558", [62], "https://doi.org/10.1073/pnas.79.8.2554"),
    (1985, "Hinton & Sejnowski", "A Learning Algorithm for Boltzmann Machines", "Cognitive Science 9(1), 147–169", [62], ""),
    (2002, "Hinton", "Training Products of Experts by Minimizing Contrastive Divergence", "Neural Computation 14(8), 1771–1800", [62], ""),
    (2006, "Hinton, Osindero & Teh", "A Fast Learning Algorithm for Deep Belief Nets", "Neural Computation 18(7), 1527–1554", [62], ""),
    (2007, "Salakhutdinov, Mnih & Hinton", "Restricted Boltzmann Machines for Collaborative Filtering", "ICML 2007", [56, 62], ""),
    (2009, "Salakhutdinov & Hinton", "Deep Boltzmann Machines", "AISTATS 2009", [62], ""),
    (2014, "Dinh, Krueger & Bengio", "NICE: Non-linear Independent Components Estimation", "ICLR 2015 Workshop", [61], "https://arxiv.org/abs/1410.8516"),
    (2016, "Dinh, Sohl-Dickstein & Bengio", "Density estimation using Real NVP", "ICLR 2017", [61], "https://arxiv.org/abs/1605.08803"),
    (2017, "Papamakarios, Pavlakou & Murray", "Masked Autoregressive Flow for Density Estimation", "NeurIPS 2017", [61], "https://arxiv.org/abs/1705.07057"),
    (2017, "Higgins et al.", "beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework", "ICLR 2017", [61], ""),
    (2017, "van den Oord, Vinyals & Kavukcuoglu", "Neural Discrete Representation Learning", "NeurIPS 2017", [61], "https://arxiv.org/abs/1711.00937"),
    (2018, "Kingma & Dhariwal", "Glow: Generative Flow with Invertible 1x1 Convolutions", "NeurIPS 2018", [61], "https://arxiv.org/abs/1807.09251"),
    (2019, "Razavi, van den Oord & Vinyals", "Generating Diverse High-Fidelity Images with VQ-VAE-2", "NeurIPS 2019", [61], "https://arxiv.org/abs/1906.00446"),
    (2019, "Grathwohl et al.", "Your Classifier is Secretly an Energy Based Model and You Should Treat it Like One", "ICLR 2020", [61], "https://arxiv.org/abs/1912.03263"),
    (2020, "Ramsauer et al.", "Hopfield Networks is All You Need", "ICLR 2021", [62, 73], "https://arxiv.org/abs/2008.02217"),
    (2014, "Goodfellow et al.", "Generative Adversarial Nets", "NeurIPS 2014", [63], "https://arxiv.org/abs/1406.2661"),
    (2014, "Mirza & Osindero", "Conditional Generative Adversarial Nets", "arXiv preprint", [63], "https://arxiv.org/abs/1411.1784"),
    (2015, "Radford, Metz & Chintala", "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks", "ICLR 2016", [63], "https://arxiv.org/abs/1511.06434"),
    (2016, "Salimans et al.", "Improved Techniques for Training GANs", "NeurIPS 2016", [63], "https://arxiv.org/abs/1606.03498"),
    (2016, "Chen et al.", "InfoGAN: Interpretable Representation Learning by Information Maximizing Generative Adversarial Nets", "NeurIPS 2016", [63], "https://arxiv.org/abs/1606.03657"),
    (2016, "Nowozin, Cseke & Tomioka", "f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization", "NeurIPS 2016", [21, 63], "https://arxiv.org/abs/1606.00709"),
    (2016, "Isola et al.", "Image-to-Image Translation with Conditional Adversarial Networks", "CVPR 2017", [63, 85], "https://arxiv.org/abs/1611.07004"),
    (2017, "Arjovsky, Chintala & Bottou", "Wasserstein GAN", "arXiv preprint", [63], "https://arxiv.org/abs/1701.07875"),
    (2017, "Gulrajani et al.", "Improved Training of Wasserstein GANs", "NeurIPS 2017", [63], "https://arxiv.org/abs/1704.00028"),
    (2017, "Zhu et al.", "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks", "ICCV 2017", [63, 85], "https://arxiv.org/abs/1703.10593"),
    (2017, "Miyato et al.", "Spectral Normalization for Generative Adversarial Networks", "ICLR 2018", [63], "https://arxiv.org/abs/1802.05957"),
    (2018, "Karras et al.", "Progressive Growing of GANs for Improved Quality, Stability, and Variation", "ICLR 2018", [63], "https://arxiv.org/abs/1710.10196"),
    (2018, "Zhang et al.", "Self-Attention Generative Adversarial Networks", "ICML 2019", [63], "https://arxiv.org/abs/1805.08318"),
    (2018, "Brock, Donahue & Simonyan", "Large Scale GAN Training for High Fidelity Natural Image Synthesis", "ICLR 2019", [63], "https://arxiv.org/abs/1809.11096"),
    (2018, "Karras, Laine & Aila", "A Style-Based Generator Architecture for Generative Adversarial Networks", "CVPR 2019", [63], "https://arxiv.org/abs/1812.04948"),
    (2019, "Park et al.", "Semantic Image Synthesis with Spatially-Adaptive Normalization", "CVPR 2019", [63], "https://arxiv.org/abs/1903.07291"),
    (2019, "Karras et al.", "Analyzing and Improving the Image Quality of StyleGAN", "CVPR 2020", [63], "https://arxiv.org/abs/1912.04958"),
    (2021, "Karras et al.", "Alias-Free Generative Adversarial Networks", "NeurIPS 2021", [63], "https://arxiv.org/abs/2106.12423"),
    (2023, "Kang et al.", "Scaling up GANs for Text-to-Image Synthesis", "CVPR 2023", [63], "https://arxiv.org/abs/2303.05511"),
    (2020, "Ho, Jain & Abbeel", "Denoising Diffusion Probabilistic Models", "NeurIPS 2020", [64], "https://arxiv.org/abs/2006.11239"),
    (2021, "Song, Meng & Ermon", "Denoising Diffusion Implicit Models", "ICLR 2021", [64], "https://arxiv.org/abs/2010.02502"),
    (2021, "Nichol & Dhariwal", "Improved Denoising Diffusion Probabilistic Models", "ICML 2021", [64], "https://arxiv.org/abs/2102.09672"),
    (2021, "Dhariwal & Nichol", "Diffusion Models Beat GANs on Image Synthesis", "NeurIPS 2021", [64], "https://arxiv.org/abs/2105.05233"),
    (2022, "Rombach et al.", "High-Resolution Image Synthesis with Latent Diffusion Models", "CVPR 2022", [64], "https://arxiv.org/abs/2112.10752"),
    (2022, "Ramesh et al.", "Hierarchical Text-Conditional Image Generation with CLIP Latents", "arXiv preprint", [64, 71], "https://arxiv.org/abs/2204.06125"),
    (2022, "Saharia et al.", "Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding", "NeurIPS 2022", [64], "https://arxiv.org/abs/2205.11487"),
    (2022, "Karras et al.", "Elucidating the Design Space of Diffusion-Based Generative Models", "NeurIPS 2022", [64], "https://arxiv.org/abs/2206.00364"),
    (2022, "Lu et al.", "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps", "NeurIPS 2022", [64], "https://arxiv.org/abs/2206.00927"),
    (2022, "Ho & Salimans", "Classifier-Free Diffusion Guidance", "arXiv preprint", [64], "https://arxiv.org/abs/2207.12598"),
    (2023, "Zhang, Rao & Agrawala", "Adding Conditional Control to Text-to-Image Diffusion Models", "ICCV 2023", [64], "https://arxiv.org/abs/2302.05543"),
    (2023, "Song et al.", "Consistency Models", "ICML 2023", [38, 64], "https://arxiv.org/abs/2303.01469"),
    (2023, "Podell et al.", "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis", "ICLR 2024", [64], "https://arxiv.org/abs/2307.01952"),
    (2024, "Esser et al.", "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", "ICML 2024", [64, 66], "https://arxiv.org/abs/2403.03206"),
    (2016, "van den Oord et al.", "Pixel Recurrent Neural Networks", "ICML 2016", [65], "https://arxiv.org/abs/1601.06759"),
    (2016, "van den Oord et al.", "WaveNet: A Generative Model for Raw Audio", "arXiv preprint", [65, 70], "https://arxiv.org/abs/1609.03499"),
    (2016, "Mehri et al.", "SampleRNN: An Unconditional End-to-End Neural Audio Generation Model", "ICLR 2017", [65], "https://arxiv.org/abs/1612.00005"),
    (2017, "Salimans et al.", "PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications", "ICLR 2017", [65], "https://arxiv.org/abs/1701.05517"),
    (2017, "Wang et al.", "Tacotron: Towards End-to-End Speech Synthesis", "Interspeech 2017", [65, 70], "https://arxiv.org/abs/1703.10135"),
    (2017, "van den Oord et al.", "Parallel WaveNet: Fast High-Fidelity Speech Synthesis", "ICML 2018", [65, 70], "https://arxiv.org/abs/1711.10433"),
    (2020, "Kong, Kim & Bae", "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis", "NeurIPS 2020", [65, 70], "https://arxiv.org/abs/2010.05646"),
    (2021, "Ramesh et al.", "Zero-Shot Text-to-Image Generation", "ICML 2021", [65, 71], "https://arxiv.org/abs/2102.12092"),
    (2022, "Borsos et al.", "AudioLM: a Language Modeling Approach to Audio Generation", "IEEE/ACM TASLP 2023", [65, 70], "https://arxiv.org/abs/2209.03143"),
    (2023, "Agostinelli et al.", "MusicLM: Generating Music From Text", "arXiv preprint", [65, 70], "https://arxiv.org/abs/2301.11325"),
    (2021, "Hoogeboom, Gritsenko & Cohen", "Autoregressive Diffusion Models", "ICLR 2022", [66], "https://arxiv.org/abs/2110.02096"),
    (2022, "Chang et al.", "MaskGIT: Masked Generative Image Transformer", "CVPR 2022", [66], "https://arxiv.org/abs/2202.04200"),
    (2023, "Chang et al.", "Muse: Text-To-Image Generation via Masked Generative Transformers", "ICML 2023", [66], "https://arxiv.org/abs/2301.00704"),
    (2024, "Chameleon Team", "Chameleon: Mixed-Modal Early-Fusion Foundation Models", "arXiv preprint", [66, 72], "https://arxiv.org/abs/2405.09818"),
    (2024, "Li et al.", "Autoregressive Image Generation without Vector Quantization", "NeurIPS 2024", [66], "https://arxiv.org/abs/2406.11831"),
    (2024, "Zhou et al.", "Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model", "arXiv preprint", [66, 72], "https://arxiv.org/abs/2408.11039"),
    (2024, "Xie et al.", "Show-o: One Single Transformer to Unify Multimodal Understanding and Generation", "ICLR 2025", [66, 72], "https://arxiv.org/abs/2408.12528"),
    (2024, "Wang et al.", "Emu3: Next-Token Prediction is All You Need", "arXiv preprint", [66, 72], "https://arxiv.org/abs/2409.18869"),
    (2013, "Girshick et al.", "Rich feature hierarchies for accurate object detection and semantic segmentation", "CVPR 2014", [67], "https://arxiv.org/abs/1311.2524"),
    (2015, "Girshick", "Fast R-CNN", "ICCV 2015", [67], "https://arxiv.org/abs/1504.08083"),
    (2015, "Ren et al.", "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", "NeurIPS 2015", [67], "https://arxiv.org/abs/1506.01497"),
    (2015, "Liu et al.", "SSD: Single Shot MultiBox Detector", "ECCV 2016", [67], "https://arxiv.org/abs/1512.02325"),
    (2015, "Redmon et al.", "You Only Look Once: Unified, Real-Time Object Detection", "CVPR 2016", [67], "https://arxiv.org/abs/1506.02640"),
    (2015, "Amodei et al.", "Deep Speech 2: End-to-End Speech Recognition in English and Mandarin", "ICML 2016", [70], "https://arxiv.org/abs/1512.02595"),
    (2015, "Chan et al.", "Listen, Attend and Spell", "ICASSP 2016", [70], "https://arxiv.org/abs/1508.01211"),
    (2016, "Lin et al.", "Feature Pyramid Networks for Object Detection", "CVPR 2017", [67], "https://arxiv.org/abs/1612.03144"),
    (2017, "He et al.", "Mask R-CNN", "ICCV 2017", [67], "https://arxiv.org/abs/1703.06870"),
    (2017, "Redmon & Farhadi", "YOLOv3: An Incremental Improvement", "arXiv preprint", [67], "https://arxiv.org/abs/1804.02767"),
    (2017, "Chen et al.", "Rethinking Atrous Convolution for Semantic Image Segmentation", "arXiv preprint", [67], "https://arxiv.org/abs/1706.05587"),
    (2017, "Cai & Vasconcelos", "Cascade R-CNN: Delving into High Quality Object Detection", "CVPR 2018", [67], "https://arxiv.org/abs/1712.00726"),
    (2017, "Shen et al.", "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions", "ICASSP 2018", [70], "https://arxiv.org/abs/1712.05884"),
    (2018, "Chen et al.", "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation", "ECCV 2018", [67], "https://arxiv.org/abs/1802.02611"),
    (2018, "Yao et al.", "MVSNet: Depth Inference for Unstructured Multi-view Stereo", "ECCV 2018", [68], "https://arxiv.org/abs/1803.02579"),
    (2018, "Schneider et al.", "wav2vec: Unsupervised Pre-training for Speech Recognition", "Interspeech 2019", [70], "https://arxiv.org/abs/1803.09017"),
    (2018, "Prenger, Valle & Catanzaro", "WaveGlow: A Flow-based Generative Network for Speech Synthesis", "ICASSP 2019", [70], "https://arxiv.org/abs/1811.00002"),
    (2018, "Wang et al.", "Non-local Neural Networks", "CVPR 2018", [69], "https://arxiv.org/abs/1711.07971"),
    (2019, "Kirillov et al.", "Panoptic Segmentation", "CVPR 2019", [67], "https://arxiv.org/abs/1801.04381"),
    (2019, "Feichtenhofer et al.", "SlowFast Networks for Video Recognition", "ICCV 2019", [69], "https://arxiv.org/abs/1812.03982"),
    (2020, "Gulati et al.", "Conformer: Convolution-augmented Transformer for Speech Recognition", "Interspeech 2020", [70], "https://arxiv.org/abs/2005.08100"),
    (2020, "Mildenhall et al.", "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis", "ECCV 2020", [68], "https://arxiv.org/abs/2003.08934"),
    (2020, "Carion et al.", "End-to-End Object Detection with Transformers", "ECCV 2020", [67], "https://arxiv.org/abs/2005.12872"),
    (2020, "Zhu et al.", "Deformable DETR: Deformable Transformers for End-to-End Object Detection", "ICLR 2021", [67], "https://arxiv.org/abs/2010.04159"),
    (2021, "Bertasius, Wang & Torresani", "Is Space-Time Attention All You Need for Video Understanding?", "ICML 2021", [69], "https://arxiv.org/abs/2102.05095"),
    (2021, "Wang et al.", "NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction", "NeurIPS 2021", [68], "https://arxiv.org/abs/2106.10689"),
    (2021, "Kim, Kong & Son", "Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech", "ICML 2021", [70], "https://arxiv.org/abs/2106.06103"),
    (2021, "Gong, Chung & Glass", "AST: Audio Spectrogram Transformer", "Interspeech 2021", [70], "https://arxiv.org/abs/2104.01778"),
    (2021, "Liu et al.", "Video Swin Transformer", "CVPR 2022", [69], "https://arxiv.org/abs/2106.13230"),
    (2021, "Chen et al.", "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", "IEEE JSTSP 2022", [48, 70], "https://arxiv.org/abs/2110.13900"),
    (2021, "Cheng et al.", "Masked-attention Mask Transformer for Universal Image Segmentation", "CVPR 2022", [67], "https://arxiv.org/abs/2112.01527"),
    (2021, "Li et al.", "Grounded Language-Image Pre-training", "CVPR 2022", [67, 71], "https://arxiv.org/abs/2112.03857"),
    (2021, "Barron et al.", "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields", "CVPR 2022", [68], "https://arxiv.org/abs/2111.12077"),
    (2022, "Müller et al.", "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding", "ACM TOG 2022", [68], "https://arxiv.org/abs/2201.05989"),
    (2022, "Tong et al.", "VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training", "NeurIPS 2022", [48, 69], "https://arxiv.org/abs/2203.12602"),
    (2022, "Zhang et al.", "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection", "ICLR 2023", [67], "https://arxiv.org/abs/2203.03605"),
    (2022, "Ho et al.", "Video Diffusion Models", "NeurIPS 2022", [69], "https://arxiv.org/abs/2204.03458"),
    (2022, "Hong et al.", "CogVideo: Large-scale Pretraining for Text-to-Video Generation via Transformers", "ICLR 2023", [69], "https://arxiv.org/abs/2205.15868"),
    (2022, "Singer et al.", "Make-A-Video: Text-to-Video Generation without Text-Video Data", "ICLR 2023", [69], "https://arxiv.org/abs/2209.14792"),
    (2022, "Ho et al.", "Imagen Video: High Definition Video Generation with Diffusion Models", "arXiv preprint", [69], "https://arxiv.org/abs/2210.02303"),
    (2022, "Radford et al.", "Robust Speech Recognition via Large-Scale Weak Supervision", "ICML 2023", [70], "https://arxiv.org/abs/2212.04356"),
    (2023, "Li et al.", "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection", "ECCV 2024", [67], "https://arxiv.org/abs/2303.05499"),
    (2023, "Kirillov et al.", "Segment Anything", "ICCV 2023", [67], "https://arxiv.org/abs/2304.02643"),
    (2023, "Kerbl et al.", "3D Gaussian Splatting for Real-Time Radiance Field Rendering", "ACM TOG 2023", [68], "https://arxiv.org/abs/2308.04079"),
    (2023, "Blattmann et al.", "Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets", "arXiv preprint", [69], "https://arxiv.org/abs/2311.10705"),
    (2023, "Wang et al.", "DUSt3R: Geometric 3D Vision Made Easy", "CVPR 2024", [68], "https://arxiv.org/abs/2312.14132"),
    (2024, "Yang et al.", "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data", "CVPR 2024", [68], "https://arxiv.org/abs/2401.10891"),
    (2024, "Yang et al.", "Depth Anything V2", "NeurIPS 2024", [68], "https://arxiv.org/abs/2406.09414"),
    (2024, "Ravi et al.", "SAM 2: Segment Anything in Images and Videos", "ICLR 2025", [67, 69], "https://arxiv.org/abs/2408.00714"),
    (2019, "Lu et al.", "ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks", "NeurIPS 2019", [71], "https://arxiv.org/abs/1908.02265"),
    (2019, "Tan & Bansal", "LXMERT: Learning Cross-Modality Encoder Representations from Transformers", "EMNLP 2019", [71], "https://arxiv.org/abs/1908.07490"),
    (2019, "Chen et al.", "UNITER: UNiversal Image-TExt Representation Learning", "ECCV 2020", [71], "https://arxiv.org/abs/1906.06725"),
    (2021, "Jia et al.", "Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision", "ICML 2021", [71], "https://arxiv.org/abs/2102.05918"),
    (2021, "Radford et al.", "Learning Transferable Visual Models From Natural Language Supervision", "ICML 2021", [29, 71], "https://arxiv.org/abs/2103.00020"),
    (2022, "Li et al.", "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", "ICML 2022", [71], "https://arxiv.org/abs/2201.12086"),
    (2022, "Alayrac et al.", "Flamingo: a Visual Language Model for Few-Shot Learning", "NeurIPS 2022", [50, 71], "https://arxiv.org/abs/2204.14198"),
    (2022, "Cherti et al.", "Reproducible scaling laws for contrastive language-image learning", "CVPR 2023", [71], "https://arxiv.org/abs/2212.07143"),
    (2022, "Lu et al.", "Unified-IO: A Unified Model for Vision, Language, and Multi-Modal Tasks", "ICLR 2023", [72], "https://arxiv.org/abs/2206.08916"),
    (2023, "Li et al.", "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models", "ICML 2023", [71], "https://arxiv.org/abs/2301.12597"),
    (2023, "Zhai et al.", "Sigmoid Loss for Language Image Pre-Training", "ICCV 2023", [71], "https://arxiv.org/abs/2303.15343"),
    (2023, "Liu et al.", "Visual Instruction Tuning", "NeurIPS 2023", [71], "https://arxiv.org/abs/2304.08485"),
    (2023, "Girdhar et al.", "ImageBind: One Embedding Space To Bind Them All", "CVPR 2023", [72], "https://arxiv.org/abs/2305.05665"),
    (2023, "Lin et al.", "SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities", "EMNLP 2023 Findings", [70, 72], "https://arxiv.org/abs/2305.11000"),
    (2023, "Dai et al.", "Emu: Enhancing Image Generation Models Using Photogenic Needles in a Haystack", "arXiv preprint", [72], "https://arxiv.org/abs/2307.05222"),
    (2023, "Bai et al.", "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond", "arXiv preprint", [71], "https://arxiv.org/abs/2308.12966"),
    (2023, "Wu et al.", "NExT-GPT: Any-to-Any Multimodal LLM", "ICML 2024", [72], "https://arxiv.org/abs/2309.05519"),
    (2023, "Lin et al.", "Video-LLaVA: Learning United Visual Representation by Alignment Before Projection", "EMNLP 2024", [69, 72], "https://arxiv.org/abs/2311.10122"),
    (2024, "Zhan et al.", "AnyGPT: Unified Multimodal LLM with Discrete Sequence Modeling", "ACL 2024", [72], "https://arxiv.org/abs/2402.12226"),
    (2013, "Simonyan, Vedaldi & Zisserman", "Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps", "ICLR 2014 Workshop", [73], "https://arxiv.org/abs/1312.6034"),
    (2016, "Selvaraju et al.", "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", "ICCV 2017", [73], "https://arxiv.org/abs/1610.02391"),
    (2016, "Ribeiro et al.", "Why Should I Trust You?: Explaining the Predictions of Any Classifier", "KDD 2016", [73], "https://arxiv.org/abs/1602.04938"),
    (2017, "Lundberg & Lee", "A Unified Approach to Interpreting Model Predictions", "NeurIPS 2017", [73], "https://arxiv.org/abs/1705.07874"),
    (2017, "Sundararajan, Taly & Yan", "Axiomatic Attribution for Deep Networks", "ICML 2017", [73], "https://arxiv.org/abs/1703.01365"),
    (2017, "Smilkov et al.", "SmoothGrad: removing noise by adding noise", "arXiv preprint", [73], "https://arxiv.org/abs/1706.03825"),
    (2017, "Kim et al.", "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)", "ICML 2018", [73], "https://arxiv.org/abs/1711.11279"),
    (2019, "Jain & Wallace", "Attention is not Explanation", "NAACL 2019", [73], "https://arxiv.org/abs/1902.10186"),
    (2019, "Tenney, Das & Pavlick", "BERT Rediscovers the Classical NLP Pipeline", "ACL 2019", [73], "https://arxiv.org/abs/1905.05950"),
    (2020, "Koh et al.", "Concept Bottleneck Models", "ICML 2020", [73], "https://arxiv.org/abs/2007.04612"),
    (2022, "Meng et al.", "Locating and Editing Factual Associations in GPT", "NeurIPS 2022", [73], "https://arxiv.org/abs/2202.05262"),
    (2022, "Olsson et al.", "In-context Learning and Induction Heads", "Transformer Circuits Thread", [73], "https://arxiv.org/abs/2209.11895"),
    (2022, "Elhage et al.", "Toy Models of Superposition", "Transformer Circuits Thread", [73], "https://arxiv.org/abs/2209.10652"),
    (2023, "Cunningham et al.", "Sparse Autoencoders Find Highly Interpretable Features in Language Models", "ICLR 2024", [73], "https://arxiv.org/abs/2309.08600"),
    (2009, "Pearl", "Causal inference in statistics: An overview", "Statistics Surveys 3, 96–146", [74], ""),
    (2015, "Peters, Bühlmann & Meinshausen", "Causal Inference by Using Invariant Prediction: Identification and Confidence Intervals", "JRSS-B 2016", [74], "https://arxiv.org/abs/1502.05082"),
    (2016, "Chernozhukov et al.", "Double/Debiased Machine Learning for Treatment and Structural Parameters", "The Econometrics Journal 21(1), 2018", [74], "https://arxiv.org/abs/1608.00060"),
    (2017, "Künzel et al.", "Metalearners for Estimating Heterogeneous Treatment Effects using Machine Learning", "PNAS 2019", [74], "https://arxiv.org/abs/1706.03461"),
    (2017, "Louizos et al.", "Causal Effect Inference with Deep Latent-Variable Models", "NeurIPS 2017", [74], "https://arxiv.org/abs/1705.08821"),
    (2017, "Wachter, Mittelstadt & Russell", "Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR", "Harvard Journal of Law & Technology 31(2), 2018", [73, 74], "https://arxiv.org/abs/1711.00399"),
    (2019, "Athey, Tibshirani & Wager", "Generalized Random Forests", "Annals of Statistics 47(2), 2019", [74], "https://arxiv.org/abs/1610.01271"),
    (2020, "Yang et al.", "CausalVAE: Disentangled Representation Learning via Neural Structural Causal Models", "CVPR 2021", [74], "https://arxiv.org/abs/2004.08697"),
    (2020, "Schölkopf et al.", "Towards Causal Representation Learning", "Proceedings of the IEEE 109(5), 2021", [74], "https://arxiv.org/abs/2102.11107"),
    (2013, "Szegedy et al.", "Intriguing properties of neural networks", "ICLR 2014", [75], "https://arxiv.org/abs/1312.6199"),
    (2014, "Goodfellow, Shlens & Szegedy", "Explaining and Harnessing Adversarial Examples", "ICLR 2015", [75], "https://arxiv.org/abs/1412.6572"),
    (2015, "Papernot et al.", "The Limitations of Deep Learning in Adversarial Settings", "IEEE EuroS&P 2016", [75], "https://arxiv.org/abs/1511.07528"),
    (2016, "Carlini & Wagner", "Towards Evaluating the Robustness of Neural Networks", "IEEE S&P 2017", [75], "https://arxiv.org/abs/1608.04644"),
    (2016, "Hendrycks & Gimpel", "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks", "ICLR 2017", [75], "https://arxiv.org/abs/1610.02136"),
    (2017, "Madry et al.", "Towards Deep Learning Models Resistant to Adversarial Attacks", "ICLR 2018", [75], "https://arxiv.org/abs/1706.06083"),
    (2017, "Brown et al.", "Adversarial Patch", "arXiv preprint", [75], "https://arxiv.org/abs/1712.09665"),
    (2019, "Cohen, Rosenfeld & Kolter", "Certified Adversarial Robustness via Randomized Smoothing", "ICML 2019", [75], "https://arxiv.org/abs/1902.02918"),
    (2019, "Sagawa et al.", "Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization", "ICLR 2020", [75], "https://arxiv.org/abs/1911.08731"),
    (2020, "Croce et al.", "RobustBench: a standardized adversarial robustness benchmark", "NeurIPS 2021 Datasets", [75], "https://arxiv.org/abs/2010.09670"),
    (2018, "Ha & Schmidhuber", "World Models", "NeurIPS 2018", [76], "https://arxiv.org/abs/1803.10122"),
    (2019, "Hafner et al.", "Learning Latent Dynamics for Planning from Pixels", "ICML 2019", [76, 77], "https://arxiv.org/abs/1811.04551"),
    (2019, "Hafner et al.", "Dream to Control: Learning Behaviors by Latent Imagination", "ICLR 2020", [76, 77], "https://arxiv.org/abs/1912.01603"),
    (2020, "Hafner et al.", "Mastering Atari with Discrete World Models", "ICLR 2021", [76, 77], "https://arxiv.org/abs/2010.02193"),
    (2022, "Micheli, Alonso & Fleuret", "Transformers are Sample-Efficient World Models", "ICLR 2023", [77, 78], "https://arxiv.org/abs/2209.00588"),
    (2023, "Hafner et al.", "Mastering Diverse Domains through World Models", "arXiv preprint", [76, 77], "https://arxiv.org/abs/2301.04104"),
    (2023, "LeCun", "A Path Towards Autonomous Machine Intelligence", "OpenReview", [76, 79], ""),
    (2023, "Wu et al.", "UniSim: A Neural Closed-Loop Sensor Simulator", "CVPR 2023", [78], "https://arxiv.org/abs/2308.01898"),
    (2023, "Assran et al.", "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture", "CVPR 2023", [48, 76], "https://arxiv.org/abs/2301.08243"),
    (2024, "Bruce et al.", "Genie: Generative Interactive Environments", "ICML 2024", [78], "https://arxiv.org/abs/2402.15391"),
    (2024, "Bardes et al.", "Revisiting Feature Prediction for Learning Visual Representations from Video", "TMLR 2024", [48, 76], "https://arxiv.org/abs/2404.13501"),
    (2024, "Valevski et al.", "Diffusion for World Modeling: Visual Details Matter in Atari", "NeurIPS 2024", [77, 78], "https://arxiv.org/abs/2405.12399"),
    (2016, "Silver et al.", "Mastering the game of Go with deep neural networks and tree search", "Nature 529, 484–489", [27, 80], "https://doi.org/10.1038/nature16961"),
    (2017, "Silver et al.", "Mastering the game of Go without human knowledge", "Nature 550, 354–359", [44, 80], "https://doi.org/10.1038/nature24270"),
    (2017, "Moravčík et al.", "DeepStack: Expert-Level Artificial Intelligence in Heads-Up No-Limit Poker", "Science 356, 508–513", [80], "https://arxiv.org/abs/1701.01724"),
    (2018, "Silver et al.", "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", "Science 362, 1140–1144", [80], "https://doi.org/10.1126/science.aar6404"),
    (2018, "Bansal et al.", "Emergent Complexity via Multi-Agent Competition", "ICLR 2018", [43, 80], "https://arxiv.org/abs/1710.03748"),
    (2019, "Vinyals et al.", "Grandmaster level in StarCraft II using multi-agent reinforcement learning", "Nature 575, 350–354", [43, 80], "https://doi.org/10.1038/s41586-019-1724-z"),
    (2019, "Brown & Sandholm", "Superhuman AI for multiplayer poker", "Science 365, 885–890", [80], "https://doi.org/10.1126/science.aay2400"),
    (2019, "Schrittwieser et al.", "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model", "Nature 588, 604–609", [77, 80], "https://arxiv.org/abs/1911.08265"),
    (2022, "Meta Fundamental AI Research Diplomacy Team", "Human-level play in the game of Diplomacy by combining language models with strategic reasoning", "Science 378, 1067–1074", [43, 80], "https://doi.org/10.1126/science.ade9097"),
    (2022, "Fawzi et al.", "Discovering faster matrix multiplication algorithms with reinforcement learning", "Nature 610, 47–53", [44, 80], "https://doi.org/10.1038/s41586-022-05165-3"),
    (2019, "Savva et al.", "Habitat: A Platform for Embodied AI Research", "ICCV 2019", [79], "https://arxiv.org/abs/1904.01201"),
    (2021, "Shridhar, Manuelli & Fox", "CLIPort: What and Where Pathways for Robotic Manipulation", "CoRL 2021", [79], "https://arxiv.org/abs/2109.12098"),
    (2022, "Ahn et al.", "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances", "CoRL 2022", [41, 79], "https://arxiv.org/abs/2204.01691"),
    (2022, "Brohan et al.", "RT-1: Robotics Transformer for Real-World Control at Scale", "RSS 2023", [79], "https://arxiv.org/abs/2212.06817"),
    (2023, "Driess et al.", "PaLM-E: An Embodied Multimodal Language Model", "ICML 2023", [71, 79], "https://arxiv.org/abs/2303.03378"),
    (2023, "Chi et al.", "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", "RSS 2023", [79], "https://arxiv.org/abs/2303.04137"),
    (2023, "Zhao et al.", "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware", "RSS 2023", [79], "https://arxiv.org/abs/2304.13705"),
    (2023, "Brohan et al.", "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control", "CoRL 2023", [79], "https://arxiv.org/abs/2307.15818"),
    (2024, "Ghosh et al.", "Octo: An Open-Source Generalist Robot Policy", "RSS 2024", [79], "https://arxiv.org/abs/2405.12213"),
    (2024, "Kim et al.", "OpenVLA: An Open-Source Vision-Language-Action Model", "CoRL 2024", [79], "https://arxiv.org/abs/2406.09246"),
    (2024, "Black et al.", "π0: A Vision-Language-Action Flow Model for General Robot Control", "arXiv preprint", [60, 79], "https://arxiv.org/abs/2410.24164"),
    (2017, "Raissi, Perdikaris & Karniadakis", "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", "Journal of Computational Physics 378, 686–707", [81], "https://arxiv.org/abs/1711.10561"),
    (2019, "Lu et al.", "DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators", "Nature Machine Intelligence 2021", [81], "https://arxiv.org/abs/1910.03193"),
    (2020, "Li et al.", "Neural Operator: Graph Kernel Network for Partial Differential Equations", "ICLR 2021 Workshop", [81], "https://arxiv.org/abs/2003.03485"),
    (2020, "Pfaff et al.", "Learning Mesh-Based Simulation with Graph Networks", "ICLR 2021", [54, 81], "https://arxiv.org/abs/2010.03409"),
    (2020, "Li et al.", "Fourier Neural Operator for Parametric Partial Differential Equations", "ICLR 2021", [81], "https://arxiv.org/abs/2010.08895"),
    (2022, "Lam et al.", "GraphCast: Learning skillful medium-range global weather forecasting", "Science 2023", [81, 84], "https://arxiv.org/abs/2212.07677"),
    (2023, "Bi et al.", "Accurate medium-range global weather forecasting with 3D neural networks", "Nature 619, 533–538", [81, 84], "https://doi.org/10.1038/s41586-023-06185-3"),
    (2023, "Kochkov et al.", "Neural general circulation models for weather and climate", "Nature 632, 1060–1066", [81, 84], "https://arxiv.org/abs/2311.07222"),
    (2017, "Schütt et al.", "SchNet: A continuous-filter convolutional neural network for modeling quantum interactions", "NeurIPS 2017", [82], "https://arxiv.org/abs/1706.08566"),
    (2017, "Xie & Grossman", "Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties", "Physical Review Letters 2018", [82], "https://arxiv.org/abs/1710.10324"),
    (2018, "Chen et al.", "Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals", "Chemistry of Materials 2019", [82], "https://arxiv.org/abs/1812.03904"),
    (2020, "Klicpera, Groß & Günnemann", "Directional Message Passing for Molecular Graphs", "ICLR 2020", [82], "https://arxiv.org/abs/2003.03123"),
    (2021, "Batzner et al.", "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials", "Nature Communications 2022", [82], "https://arxiv.org/abs/2101.03164"),
    (2022, "Liao & Smidt", "Equiformer: Equivariant Graph Attention Transformer for 3D Atomistic Graphs", "ICLR 2023", [82], "https://arxiv.org/abs/2206.01191"),
    (2022, "Batatia et al.", "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields", "NeurIPS 2022", [82], "https://arxiv.org/abs/2206.07697"),
    (2020, "Senior et al.", "Improved protein structure prediction using potentials from deep learning", "Nature 577, 706–710", [83], "https://doi.org/10.1038/s41586-019-1923-7"),
    (2021, "Jumper et al.", "Highly accurate protein structure prediction with AlphaFold", "Nature 596, 583–589", [83], "https://doi.org/10.1038/s41586-021-03819-2"),
    (2021, "Baek et al.", "Accurate prediction of protein structures and interactions using a three-track neural network", "Science 373, 871–876", [83], "https://doi.org/10.1126/science.abj8754"),
    (2021, "Mirdita et al.", "ColabFold: making protein folding accessible to all", "Nature Methods 19, 679–682", [83], "https://arxiv.org/abs/2110.15214"),
    (2022, "Dauparas et al.", "Robust deep learning-based protein sequence design using ProteinMPNN", "Science 378, 49–56", [82, 83], "https://doi.org/10.1126/science.add2187"),
    (2022, "Ahdritz et al.", "OpenFold: Retraining AlphaFold2 yields new insights into its learning mechanisms and capacity for generalization", "Nature Methods 2024", [83], ""),
    (2023, "Lin et al.", "Evolutionary-scale prediction of atomic-level protein structure with a language model", "Science 379, 1123–1130", [83], "https://doi.org/10.1126/science.ade2574"),
    (2023, "Watson et al.", "De novo design of protein structure and function with RFdiffusion", "Nature 620, 1089–1100", [83], "https://doi.org/10.1038/s41586-023-06415-8"),
    (2024, "Abramson et al.", "Accurate structure prediction of biomolecular interactions with AlphaFold 3", "Nature 630, 493–500", [83], "https://doi.org/10.1038/s41586-024-07487-w"),
    (2022, "Pathak et al.", "FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators", "arXiv preprint", [84], "https://arxiv.org/abs/2202.11214"),
    (2023, "Chen et al.", "FengWu: Pushing the Skillful Global Medium-range Weather Forecast beyond 10 Days Lead", "arXiv preprint", [84], "https://arxiv.org/abs/2304.02948"),
    (2023, "Rasp et al.", "WeatherBench 2: A benchmark for the next generation of data-driven global weather models", "JAMES 2024", [84], "https://arxiv.org/abs/2308.15560"),
    (2023, "Price et al.", "GenCast: Diffusion-based ensemble forecasting for medium-range weather", "Nature 2024", [64, 84], "https://arxiv.org/abs/2312.15796"),
    (2023, "Bodnar et al.", "A Foundation Model for the Earth System", "Nature 2025", [84], "https://arxiv.org/abs/2405.13063"),
    (2017, "Jin et al.", "Deep Convolutional Neural Network for Inverse Problems in Imaging", "IEEE Transactions on Image Processing 2017", [85], "https://arxiv.org/abs/1611.03673"),
    (2017, "Ulyanov, Vedaldi & Lempitsky", "Deep Image Prior", "CVPR 2018", [85], "https://arxiv.org/abs/1711.10925"),
    (2018, "Adler & Öktem", "Learned Primal-Dual Reconstruction", "IEEE Transactions on Medical Imaging 2018", [85], "https://arxiv.org/abs/1707.06474"),
    (2018, "Lehtinen et al.", "Noise2Noise: Learning Image Restoration without Clean Data", "ICML 2018", [85], "https://arxiv.org/abs/1803.04189"),
    (2018, "Zbontar et al.", "fastMRI: An Open Dataset and Benchmarks for Accelerated MRI", "arXiv preprint", [85], "https://arxiv.org/abs/1811.08839"),
    (2018, "Krull, Buchholz & Jug", "Noise2Void - Learning Denoising from Single Noisy Images", "CVPR 2019", [85], "https://arxiv.org/abs/1811.10980"),
    (2020, "Zhong et al.", "CryoDRGN: Reconstruction of heterogeneous cryo-EM structures using neural networks", "Nature Methods 2021", [85], "https://arxiv.org/abs/2003.13977"),
    (2022, "Chung & Ye", "Score-based diffusion models for accelerated MRI", "Medical Image Analysis 2022", [64, 85], "https://arxiv.org/abs/2110.05243"),
    (2012, "Dwork et al.", "Fairness Through Awareness", "ITCS 2012", [86], "https://arxiv.org/abs/1102.3917"),
    (2016, "Bolukbasi et al.", "Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings", "NeurIPS 2016", [86], "https://arxiv.org/abs/1607.06520"),
    (2016, "Hardt, Price & Srebro", "Equality of Opportunity in Supervised Learning", "NeurIPS 2016", [86], "https://arxiv.org/abs/1610.02413"),
    (2016, "Abadi et al.", "Deep Learning with Differential Privacy", "ACM CCS 2016", [86], "https://arxiv.org/abs/1607.00133"),
    (2016, "Shokri, Stronati, Song & Shmatikov", "Membership Inference Attacks Against Machine Learning Models", "IEEE S&P 2017", [86], "https://arxiv.org/abs/1610.05820"),
    (2017, "McMahan et al.", "Communication-Efficient Learning of Deep Networks from Decentralized Data", "AISTATS 2017", [86], "https://arxiv.org/abs/1602.05629"),
    (2017, "Kusner et al.", "Counterfactual Fairness", "NeurIPS 2017", [74, 86], "https://arxiv.org/abs/1703.06856"),
    (2018, "Gebru et al.", "Datasheets for Datasets", "Communications of the ACM 2021", [30, 86, 87], "https://arxiv.org/abs/1803.09010"),
    (2018, "Mitchell et al.", "Model Cards for Model Reporting", "FAT* 2019", [86, 87], "https://arxiv.org/abs/1810.03993"),
    (2020, "Carlini et al.", "Extracting Training Data from Large Language Models", "USENIX Security 2021", [86], "https://arxiv.org/abs/2012.07805"),
    (2021, "Bender et al.", "On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?", "FAccT 2021", [86, 87], ""),
    (2022, "Carlini et al.", "Membership Inference Attacks From First Principles", "IEEE S&P 2022", [86], "https://arxiv.org/abs/2112.03570"),
    (2010, "Gama et al.", "A Survey on Concept Drift Adaptation", "ACM Computing Surveys 2014", [87], "https://arxiv.org/abs/1010.4784"),
    (2015, "Sculley et al.", "Hidden Technical Debt in Machine Learning Systems", "NeurIPS 2015", [87], ""),
    (2017, "Gebru et al.", "Data Statements for Natural Language Processing", "TACL 2018", [30, 87], "https://arxiv.org/abs/1708.08169"),
    (2018, "Rabanser, Günnemann & Lipton", "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", "NeurIPS 2019", [87], "https://arxiv.org/abs/1810.11953"),
    (2021, "Sambasivan et al.", "Everyone wants to do the model work, not the data work: Data Cascades in High-Stakes AI", "CHI 2021", [87], ""),
    (2021, "Northcutt, Athalye & Mueller", "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", "NeurIPS 2021 Datasets", [87], "https://arxiv.org/abs/2103.14749"),
]


def _bt(s):
    return s.replace("`", chr(96))


def build_classic_papers():
    by_ch = {n: [] for n in CHAPTERS}
    seen = set()
    for year, authors, title, venue, chapters, link in PAPERS:
        key = (title, year)
        if key in seen:
            continue
        seen.add(key)
        for c in chapters:
            if c not in CHAPTERS:
                raise SystemExit("unknown chapter %r for paper %r" % (c, title))
            by_ch[c].append((year, authors, title, venue, link))
    for c in by_ch:
        by_ch[c].sort(key=lambda x: (x[0], x[1], x[2]))

    lines = [
        "# 经典论文与章节对应表",
        "",
        "本页把与全书各章主题直接相关的**经典论文与代表性工作**按章对应列出，便于在读完一章后回到原始文献、",
        "或在读论文时反查书中对应章节。共收录 **%d 篇/项**（去重后），覆盖 **%d 章**。" % (len(seen), sum(1 for v in by_ch.values() if v)),
        "",
        "> 说明：这是编者整理的**导读性**清单，不追求穷尽；链接优先给出 arXiv 或 DOI，无稳定链接的只列书目信息。",
        "> 各章更完整的参考文献见正文各节的「拓展阅读」与 [参考文献](references.md)。",
        "> 配套页面：[按研究方向划分的学习路线](learning-paths.md) · [知识图谱与先修关系](knowledge-graph.md) · [数学公式速查](math-cheatsheet.md)",
        "> 机器可读数据：[references/classic-papers.json](https://github.com/SIITW/d2l-extended/blob/main/references/classic-papers.json)",
        "",
        "## 按篇汇总",
        "",
        "| 篇 | 章数 | 论文/作品数 |",
        "|---|---:|---:|",
    ]
    part_ch = {}
    for n in ORDER:
        p = CHAPTERS[n]["part"]
        part_ch.setdefault(p, []).append(n)
    for p, nums in part_ch.items():
        cnt = sum(len(by_ch[n]) for n in nums)
        lines.append("| %s | %d | %d |" % (p, len(nums), cnt))
    lines += [
        "",
        "## 全部对应表（按章号排序）",
        "",
        "| 章 | 年份 | 作者 | 论文 / 作品 | 发表出处 |",
        "|---:|---:|---|---|---|",
    ]
    for n in sorted(by_ch):
        for year, authors, title, venue, link in by_ch[n]:
            t = "[%s](%s)" % (title, link) if link else title
            lines.append("| %d | %d | %s | %s | %s |" % (n, year, authors, t, venue))
    lines += [
        "",
        "## 使用建议",
        "",
        "- **先读综述再看原始论文**：每章首页与节末的「小结」会指出该章最值得先读的 1–2 篇；本表给出更长的线索。",
        "- **按路线选读**：结合 [学习路线](learning-paths.md) 中每一阶段的章节顺序，挑对应章的论文精读。",
        "- **核对实现**：论文中的公式与记号常与本书不同；对照 [数学公式速查](math-cheatsheet.md) 与对应章节的推导可以更快对齐。",
        "",
    ]
    with open(os.path.join(DOCS, "classic-papers.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    data = []
    for year, authors, title, venue, chapters, link in PAPERS:
        data.append({
            "year": year, "authors": authors, "title": title, "venue": venue,
            "chapters": chapters, "chapters_titles": [CHAPTERS[c]["title"] for c in chapters],
            "link": link,
        })
    data.sort(key=lambda d: (d["chapters"][0], d["year"], d["title"]))
    with open(os.path.join(REF, "classic-papers.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return len(data), len(by_ch)


def build_math_cheatsheet():
    lines = [
        r"# 数学公式速查",
        r"",
        r"本页把全书反复用到的数学公式按主题集中列出，便于做题、读论文或听课时随手查阅。每条公式后标注主要出现的章节，",
        r"推导与记号约定以对应章节正文为准。",
        r"",
        r"> 配套页面：[按研究方向划分的学习路线](learning-paths.md) · [知识图谱与先修关系](knowledge-graph.md) · [经典论文与章节对应表](classic-papers.md)",
        r"> 本页是编者整理的速查表，不是形式化公式手册；若与正文推导有出入，以正文与原始文献为准。",
        r"",
        r"## 1. 线性代数（第 17 章）",
        r"",
        r"**内积与范数**（第 17.1–17.2 节）",
        r"",
        r"$$\langle x, y\rangle = x^\top y, \qquad \|x\|_2 = \sqrt{x^\top x}, \qquad \|x\|_1 = \sum_i |x_i|, \qquad \|A\|_F = \sqrt{\sum_{ij} A_{ij}^2}$$",
        r"",
        r"$$\|A\|_2 = \sigma_{\max}(A) = \sqrt{\lambda_{\max}(A^\top A)}, \qquad |\langle x, y\rangle| \le \|x\|_2 \|y\|_2$$",
        r"",
        r"**矩阵与迹**（第 17.3–17.5 节）",
        r"",
        r"$$(AB)^\top = B^\top A^\top, \qquad (AB)^{-1} = B^{-1} A^{-1}, \qquad \operatorname{tr}(AB) = \operatorname{tr}(BA)$$",
        r"",
        r"$$\operatorname{tr}(A) = \sum_i \lambda_i, \qquad \det(A) = \prod_i \lambda_i, \qquad \|A\|_F^2 = \operatorname{tr}(A^\top A) = \sum_i \sigma_i^2$$",
        r"",
        r"**谱分解与 SVD**（第 17.6–17.8 节）",
        r"",
        r"$$A = Q \Lambda Q^\top \quad (A = A^\top), \qquad A = U \Sigma V^\top, \qquad A^{+} = V \Sigma^{+} U^\top$$",
        r"",
        r"**二次型与梯度**",
        r"",
        r"$$A \succeq 0 \iff x^\top A x \ge 0\ \ \forall x, \qquad \nabla_x\, x^\top A x = (A + A^\top) x, \qquad \nabla_x^2\, x^\top A x = A + A^\top$$",
        r"",
        r"$$\nabla_x\, b^\top x = b, \qquad \nabla_x\, \|x\|_2 = \frac{x}{\|x\|_2}, \qquad \nabla_x\, \|Ax - b\|_2^2 = 2 A^\top (Ax - b)$$",
        r"",
        r"## 2. 微积分与自动微分（第 18 章）",
        r"",
        r"**链式法则与 Jacobian**",
        r"",
        r"$$\frac{d}{dx} f(g(x)) = f'(g(x))\, g'(x), \qquad J_{ij} = \frac{\partial y_i}{\partial x_j}, \qquad J_{f \circ g} = J_f(g(x))\, J_g(x)$$",
        r"",
        r"**多元 Taylor 展开**",
        r"",
        r"$$f(x + \epsilon) = f(x) + \epsilon^\top \nabla f(x) + \tfrac{1}{2} \epsilon^\top H(x) \epsilon + o(\|\epsilon\|^2), \qquad H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$",
        r"",
        r"**反向传播**（第 5 章、第 18.5 节）",
        r"",
        r"$$z^l = W^l h^{l-1} + b^l, \qquad h^l = \phi(z^l), \qquad \delta^L = \frac{\partial \ell}{\partial z^L}$$",
        r"",
        r"$$\delta^l = \left( (W^{l+1})^\top \delta^{l+1} \right) \odot \phi'(z^l), \qquad \frac{\partial \ell}{\partial W^l} = \delta^l (h^{l-1})^\top, \qquad \frac{\partial \ell}{\partial b^l} = \delta^l$$",
        r"",
        r"**Softmax 的 Jacobian**",
        r"",
        r"$$\sigma(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}, \qquad \frac{\partial \sigma_i}{\partial z_j} = \sigma_i (\delta_{ij} - \sigma_j)$$",
        r"",
        r"## 3. 优化（第 13、19、22 章）",
        r"",
        r"**基本概念**（第 19.1–19.4 节）",
        r"",
        r"$$f(\lambda x + (1-\lambda) y) \le \lambda f(x) + (1-\lambda) f(y)\quad (\text{凸函数})$$",
        r"",
        r"$$\|\nabla f(x) - \nabla f(y)\| \le L \|x - y\|\quad (L\text{-光滑}), \qquad f(y) \ge f(x) + \nabla f(x)^\top (y-x) + \frac{\mu}{2}\|y-x\|^2\quad (\mu\text{-强凸})$$",
        r"",
        r"$$\kappa = \frac{L}{\mu}\quad (\text{条件数})$$",
        r"",
        r"**梯度下降与收敛**（第 13.1–13.2 节）",
        r"",
        r"$$x_{t+1} = x_t - \eta \nabla f(x_t)$$",
        r"",
        r"光滑凸且 $0 < \eta \le 1/L$ 时 $f(x_t) - f(x^*) \le \frac{\|x_0 - x^*\|^2}{2\eta t}$；$\mu$-强凸时取 $\eta = 1/L$ 有线性收敛 $f(x_t)-f(x^*) \le (1 - \mu/L)^t \cdot \frac{L}{2}\|x_0-x^*\|^2$。",
        r"",
        r"**随机梯度下降（SGD）**",
        r"",
        r"$$g_t = \nabla f_i(x_t), \qquad \mathbb{E}[g_t \mid x_t] = \nabla f(x_t), \qquad x_{t+1} = x_t - \eta_t g_t$$",
        r"",
        r"**动量与自适应方法**（第 13.5–13.11 节）",
        r"",
        r"$$v_t = \beta v_{t-1} + g_t, \qquad x_{t+1} = x_t - \eta v_t$$",
        r"",
        r"$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$",
        r"",
        r"$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \quad (\text{Adam})$$",
        r"",
        r"**牛顿法与约束优化**",
        r"",
        r"$$x_{t+1} = x_t - H(x_t)^{-1} \nabla f(x_t)$$",
        r"",
        r"$$\mathcal{L}(x,\lambda,\mu) = f(x) + \sum_i \lambda_i g_i(x) + \sum_j \mu_j h_j(x),\qquad \lambda_i \ge 0,\ \lambda_i g_i(x) = 0 \quad (\text{KKT 互补松弛})$$",
        r"",
        r"## 4. 概率与统计（第 20、24、25 章）",
        r"",
        r"**期望、方差与协方差**",
        r"",
        r"$$\mathbb{E}[X] = \sum_x x\, p(x), \qquad \operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}X)^2] = \mathbb{E}[X^2] - (\mathbb{E}X)^2$$",
        r"",
        r"$$\operatorname{Cov}(X,Y) = \mathbb{E}[(X-\mathbb{E}X)(Y-\mathbb{E}Y)], \qquad \mathbb{E}[\|X\|^2] = \operatorname{Var}(X) + \|\mathbb{E}X\|^2$$",
        r"",
        r"**贝叶斯公式、MLE 与 MAP**",
        r"",
        r"$$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta) p(\theta)}{p(\mathcal{D})}, \qquad \theta_{\mathrm{ML}} = \arg\max_\theta \prod_i p(x_i \mid \theta), \qquad \theta_{\mathrm{MAP}} = \arg\max_\theta \left(\log p(\mathcal{D}\mid\theta) + \log p(\theta)\right)$$",
        r"",
        r"**常见分布**",
        r"",
        r"$$\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right), \qquad p(x) = |\det A|^{-1/2} (2\pi)^{-d/2} \exp\!\left(-\tfrac{1}{2}(x-\mu)^\top A^{-1}(x-\mu)\right)$$",
        r"",
        r"$$p(x \mid \theta) = h(x) \exp\!\left(\langle \eta(\theta), T(x)\rangle - A(\theta)\right) \quad (\text{指数族})$$",
        r"",
        r"**集中不等式与极限定理**",
        r"",
        r"$$\mathbb{P}(X \ge t) \le \frac{\mathbb{E}X}{t}, \qquad \mathbb{P}(|X - \mathbb{E}X| \ge t) \le \frac{\operatorname{Var}(X)}{t^2} \quad (\text{Markov / Chebyshev})$$",
        r"",
        r"$$\mathbb{P}\!\left(\left|\bar{X}_n - \mathbb{E}X\right| \ge t\right) \le 2\exp\!\left(-\frac{2n t^2}{(b-a)^2}\right)\quad (X_i \in [a,b],\ \text{Hoeffding})$$",
        r"",
        r"$$\frac{\sqrt{n}(\bar{X}_n - \mu)}{\sigma} \xrightarrow{d} \mathcal{N}(0,1) \quad (\text{中心极限定理})$$",
        r"",
        r"**高斯过程**（第 24 章）",
        r"",
        r"$$f \sim \mathcal{GP}(m, k), \qquad f(\mathbf{x}) \mid \mathcal{D} \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$$",
        r"",
        r"$$\mu(\mathbf{x}) = k(\mathbf{x}, X)\,(K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \sigma^2(\mathbf{x}) = k(\mathbf{x}, \mathbf{x}) - k(\mathbf{x}, X)\,(K + \sigma_n^2 I)^{-1} k(X, \mathbf{x})$$",
        r"",
        r"## 5. 信息论与散度（第 21 章）",
        r"",
        r"**熵与互信息**",
        r"",
        r"$$H(X) = -\sum_x p(x) \log p(x), \qquad H(X \mid Y) = -\sum_{x,y} p(x,y) \log p(x \mid y)$$",
        r"",
        r"$$I(X; Y) = H(X) - H(X \mid Y) = H(X) + H(Y) - H(X, Y) = D_{\mathrm{KL}}(p(x,y) \,\|\, p(x) p(y))$$",
        r"",
        r"**KL 散度、交叉熵与 JS 散度**",
        r"",
        r"$$D_{\mathrm{KL}}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0, \qquad H(p, q) = -\sum_x p(x) \log q(x) = H(p) + D_{\mathrm{KL}}(p \,\|\, q)$$",
        r"",
        r"$$D_{\mathrm{JS}}(p \,\|\, q) = \tfrac{1}{2} D_{\mathrm{KL}}\!\left(p \,\|\, \tfrac{p+q}{2}\right) + \tfrac{1}{2} D_{\mathrm{KL}}\!\left(q \,\|\, \tfrac{p+q}{2}\right)$$",
        r"",
        r"**f-散度与对比估计**",
        r"",
        r"$$D_f(p \,\|\, q) = \sum_x q(x)\, f\!\left(\frac{p(x)}{q(x)}\right)$$",
        r"",
        r"$$D_{\mathrm{KL}}(p \,\|\, q) = \sup_{T} \left( \mathbb{E}_{x \sim p}[T(x)] - \log \mathbb{E}_{x \sim q}[e^{T(x)}] \right) \quad (\text{Donsker–Varadhan / MINE})$$",
        r"",
        r"$$\mathcal{L}_{\mathrm{InfoNCE}} = -\log \frac{\exp(\operatorname{sim}(z, z^+) / \tau)}{\exp(\operatorname{sim}(z, z^+)/\tau) + \sum_{j=1}^{K} \exp(\operatorname{sim}(z, z_j^-)/\tau)}$$",
        r"",
        r"数据处理的直观含义：对任意马尔可夫链 $X \to Y \to Z$ 有 $I(X; Z) \le I(X; Y)$。",
        r"",
        r"## 6. 深度学习核心公式",
        r"",
        r"**线性回归与 softmax 分类**（第 2–3 章）",
        r"",
        r"$$\ell(\mathbf{w}, b) = \frac{1}{2n}\sum_{i=1}^n (\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)})^2, \qquad \mathbf{w}^* = (X^\top X)^{-1} X^\top \mathbf{y}$$",
        r"",
        r"$$\hat{\mathbf{y}} = \operatorname{softmax}(\mathbf{o}), \qquad \ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_k y_k \log \hat{y}_k, \qquad \frac{\partial \ell}{\partial \mathbf{o}} = \hat{\mathbf{y}} - \mathbf{y}$$",
        r"",
        r"**多层感知机与激活函数**（第 4 章）",
        r"",
        r"$$\mathbf{h} = \phi(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \mathbf{o} = W_2 \mathbf{h} + \mathbf{b}_2, \qquad \operatorname{ReLU}(x) = \max(0, x)$$",
        r"",
        r"$$\sigma(x) = \frac{1}{1+e^{-x}},\quad \sigma'(x) = \sigma(x)(1-\sigma(x)); \qquad \tanh'(x) = 1 - \tanh^2(x)$$",
        r"",
        r"**卷积与归一化**（第 6–7 章）",
        r"",
        r"$$H_{\mathrm{out}} = \left\lfloor \frac{H - k + 2p}{s} \right\rfloor + 1, \qquad W_{\mathrm{out}} = \left\lfloor \frac{W - k + 2p}{s} \right\rfloor + 1$$",
        r"",
        r"$$\operatorname{BN}(x) = \gamma \odot \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \beta, \qquad \operatorname{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$",
        r"",
        r"**注意力与 Transformer**（第 10–11 章）",
        r"",
        r"$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$",
        r"",
        r"$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h) W^O, \qquad \operatorname{head}_i = \operatorname{Attention}(X W_i^Q, X W_i^K, X W_i^V)$$",
        r"",
        r"$$\operatorname{PE}_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad \operatorname{PE}_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$",
        r"",
        r"$$\text{KV cache 显存（字节）} \approx 2 \times L \times n_{\mathrm{kv}} \times d_{\mathrm{head}} \times b \times T \times \text{精度字节数}$$",
        r"",
        r"**参数高效微调与偏好优化**（第 34–35 章）",
        r"",
        r"$$\Delta W = B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d,k) \quad (\text{LoRA})$$",
        r"",
        r"$$\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$",
        r"",
        r"$$\mathcal{L}^{\mathrm{CLIP}}(\theta) = -\mathbb{E}\!\left[\log \frac{\exp(\operatorname{sim}(x_i, y_i)/\tau)}{\sum_j \exp(\operatorname{sim}(x_i, y_j)/\tau)} + \log \frac{\exp(\operatorname{sim}(x_i, y_i)/\tau)}{\sum_j \exp(\operatorname{sim}(x_j, y_i)/\tau)}\right]$$",
        r"",
        r"**强化学习与策略梯度**（第 26–27、35 章）",
        r"",
        r"$$V^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{t=0}^{\infty} \gamma^t r_t \mid s_0 = s\right], \qquad Q^\pi(s,a) = \mathbb{E}_\pi\!\left[r_0 + \gamma V^\pi(s_1) \mid s_0=s, a_0=a\right]$$",
        r"",
        r"$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right], \qquad \mathcal{L}^{\mathrm{CLIP}}(\theta) = \mathbb{E}\!\left[\min\!\left(r_t \hat{A}_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$",
        r"",
        r"**生成模型**（第 47、60–64 章）",
        r"",
        r"$$\log p(x) \ge \mathbb{E}_{q(z \mid x)}\!\left[\log p(x \mid z)\right] - D_{\mathrm{KL}}\!\left(q(z \mid x) \,\|\, p(z)\right) \quad (\text{VAE / ELBO})$$",
        r"",
        r"$$\min_G \max_D\ \mathbb{E}_{x \sim p_{\mathrm{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))] \quad (\text{GAN})$$",
        r"",
        r"$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t; \sqrt{\bar{\alpha}_t}\, x_0, (1 - \bar{\alpha}_t) I\right), \qquad \mathcal{L}_{\mathrm{DDPM}} = \mathbb{E}_{x_0, \epsilon, t}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$",
        r"",
        r"$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t, x_0, x_1}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right], \qquad x_t = (1-t) x_0 + t x_1 \quad (\text{flow matching})$$",
        r"",
        r"## 7. 复杂度速查",
        r"",
        r"| 模块 | 典型时间复杂度 | 说明 |",
        r"|---|---|---|",
        r"| 自注意力（序列长 $n$，维度 $d$） | $O(n^2 d)$ | 长序列的主要瓶颈；FlashAttention 降的是显存与 IO，不改变渐近复杂度 |",
        r"| 状态空间模型（SSM） | $O(n d)$ 递推 / $O(n \log n)$ 并行扫描 | 第 12 章；选择性机制会增加门控开销 |",
        r"| 卷积层（输出尺寸 $m \times m$，核 $k \times k$，通道 $c_{in}, c_{out}$） | $O(m^2 k^2 c_{in} c_{out})$ | 第 6–7 章；可用 im2col 或 FFT 优化 |",
        r"| 混合专家（MoE）前向 | 每个 token 仅激活 $k$ 个专家 | 总参数量大、激活参数量小；代价是负载均衡与通信 |",
        r"| 训练算力估算 | 约 $6 N D$ FLOPs | $N$ 为可训练参数量，$D$ 为训练 token 数（前向 2、反向 4 的常用估算） |",
        r"| 自回归解码一步 | $O(n d^2 + n^2 d)$ | 加上 KV cache 访存后往往受显存带宽限制 |",
        r"",
        r"## 8. 常用记号约定",
        r"",
        r"- $\mathbf{x}$（粗体小写）表示向量，$X$ 或 $\mathbf{X}$（粗体大写）表示矩阵，$x_i$ 表示第 $i$ 个分量，$x^{(i)}$ 表示第 $i$ 个样本。",
        r"- $\odot$ 表示逐元素乘积（Hadamard 积），$\sigma(\cdot)$ 在概率语境中是 Sigmoid，在分类语境中也常用来表示 softmax；本表按上下文分别注明。",
        r"- $\log$ 在信息论公式中默认以 2 为底（单位为比特），在连续分布与优化中通常以 $e$ 为底；底数只差一个常数因子，不影响 argmax 与散度的非负性。",
        r"",
    ]
    with open(os.path.join(DOCS, "math-cheatsheet.md"), "w", encoding="utf-8") as fh:
        fh.write(_bt("\n".join(lines)))
    return len(lines)


def build_errata():
    stamp = "2026-12-17"
    nb_code, nb_md, nb_bad = 5131, 12066, 958
    try:
        with open(os.path.join(REPO, "notebooks", "index.json"), encoding="utf-8") as fh:
            tot = json.load(fh).get("totals", {})
        nb_code = tot.get("code_cells", nb_code)
        nb_md = tot.get("markdown_cells", nb_md)
        nb_bad = tot.get("syntax_errors", nb_bad)
    except Exception:
        pass
    lines = [
        "# 社区勘误与版本记录",
        "",
        "本书与在线阅读站点欢迎读者提交勘误、改进建议与公式/图表/翻译的校正。本页说明**怎么报告**、",
        "**我们怎么处理**、**目前已知的转换遗留问题**，以及各阶段的版本记录。",
        "",
        "## 提交勘误",
        "",
        "1. **推荐**：在 GitHub 仓库提交勘误 Issue，使用专用表单（会自动带上版本、位置、问题类型、描述、建议与依据等字段）：",
        "   [新建勘误 Issue](https://github.com/SIITW/d2l-extended/issues/new?template=erratum.yml)。",
        "2. 也可以直接在 [Issues 列表](https://github.com/SIITW/d2l-extended/issues) 中搜索是否已有人报告；若已有，请在原 Issue 下补充信息。",
        "3. 如果您希望直接修改 Markdown：请阅读 [CONTRIBUTING.md](https://github.com/SIITW/d2l-extended/blob/main/CONTRIBUTING.md)，",
        "   遵循要求**只改 `docs/`、`assets/`、`scripts/` 等公开内容，不要提交原始 LaTeX 源码或大 PDF**。",
        "",
        "一份好的勘误报告通常包含：",
        "",
        "- **版本**：在线阅读站点访问时间、仓库提交哈希，或发行版版本号（如 v1.0.0）；",
        "- **位置**：章/节号、公式编号、图表标题、或页面的完整链接；",
        "- **问题类型**：文字、公式、插图/表格、代码/输出、交叉引用、署名/许可等；",
        "- **依据**：原文出处、推导步骤或可复现的链接。",
        "",
        "## 处理流程",
        "",
        "| 阶段 | 做什么 | 读者能看到什么 |",
        "|---|---|---|",
        "| 受理 | 给 Issue 打 `erratum` 标签并确认可复现 | Issue 上的标签与回复 |",
        "| 核实 | 对照原书、论文与转换脚本判断是**内容错误**还是**转换遗留** | 核实结论与依据 |",
        "| 修正 | 修改 `docs/` 对应 Markdown 或转换/生成脚本；若属原书内容问题同步记录 | 一个关联 Issue 的提交 |",
        "| 发布 | 推送后 GitHub Pages 自动重新构建；重要修正记入 `CHANGELOG.md` | 站点更新与更新日志 |",
        "",
        "> 说明：`docs/` 下的正文由第二阶段转换脚本生成，**原始 LaTeX 源码不随仓库分发**；",
        "> 因此对正文内容的修正以 Markdown 为准，生成脚本中的规则也会同步更新，避免下次重新生成时回退。",
        "",
        "## 已知的转换遗留与当前边界",
        "",
        "以下是编者已经知道的边界与遗留问题，欢迎以勘误 Issue 认领：",
        "",
        "### 第二阶段（LaTeX → Markdown）",
        "",
        "根据 [`scripts/CONVERSION_REPORT.md`](https://github.com/SIITW/d2l-extended/blob/main/scripts/CONVERSION_REPORT.md) 的统计：",
        "",
        "- **交叉引用降级 830 处**：这些 label 不在 87 章正文范围内，链接文字保留为纯文本——其中指向前言「代码」一节的 `sec:code:` 631 处、",
        "  版本记录 `version:` 121 处、篇标题锚点 `route:` 54 处、教材例题 `bx:` 19 处、`bibsource:` 3 处、前言章标签 `ch:` 2 处。",
        "- **印刷页码标记 347 处**：Markdown/在线阅读版没有纸质页码，相应标记已丢弃。",
        "- **图表与公式**：1459 幅 TikZ 图全部转换为 SVG（XML 校验全部通过），1119 幅原书插图保留为 WebP；",
        "  GitHub 不支持的 LaTeX 命令（如 `\\operatorname`）已在转换时替换为兼容写法。若在浏览器中仍见公式渲染异常，请按上述表单报告具体页面。",
        "- **2026-12-17 已修复的转换遗留**（详见 `CHANGELOG.md`）：5 处 longtable 退化为 LaTeX 源文本 → 已改为 GFM 表格；",
        "  `\\allowbreak` 拆断代码标识符（30 处）→ 已合并；纯文本转义残留（百分号/与号/变音符/续行反斜杠/图题「图内：」）→ 已清理；",
        "  被标为 `text` 的 211 个 Python 代码块 → 已改标 `python` 并重新抽取 Notebook。",
        "",
        "### 第三阶段（MkDocs 在线阅读站点）",
        "",
        "- 站点使用 MathJax 渲染公式；刷新或跨页跳转后若个别公式未立即排版，切换一次页面或刷新即可。",
        "- 2026-12-17 起，`scripts/mkdocs_hooks.py` 在构建后把搜索索引改为 UTF-8 直写（不再使用 `\\uXXXX` 转义）：原始体积 66.6 MB → 39.6 MB（gzip 13.4 MB → 11.9 MB），条目与内容不变；搜索仍覆盖中文正文、导读页面与工具页。",
        "- 篇—章结构已按 PDF 目录重排（62/87 章归位），旧地址由构建钩子写出跳转页（共 816 个）指向新位置。",
        "",
        "### 第四阶段（Notebook 与导读资源）",
        "",
        "- **配套 Notebook**（[notebooks/](https://github.com/SIITW/d2l-extended/tree/main/notebooks)）由中文正文自动抽取代码块生成，共 87 章、%d 个代码单元（另有 %d 个 Markdown 单元），**尚未在 CI 中执行**；" % (nb_code, nb_md),
        "  其中 %d 个代码单元是依赖上下文的片段（如续行、占位省略号、需要 GPU/数据集的示例），不能单独通过语法解析，已在 `notebooks/README.md` 如实标注。" % nb_bad,
        "- **学习路线、知识图谱、架构图索引、经典论文对应表、数学公式速查**由 `scripts/build_guides.py` 半自动生成：",
        "  先修关系与论文清单为编者整理，架构图索引按题注关键词筛选，均属于**导读性**材料，可能与正文细节存在出入；欢迎指出遗漏。",
        "- **章节独立下载的 ZIP** 由 `scripts/export_chapter.py` 在本地生成（不纳入 Git），请以脚本与在线文件为准。",
        "",
        "### 覆盖范围（与 PDF 的差异）",
        "",
        "- 在线阅读版与 `docs/` 仅覆盖 **87 章正文**（含各章数学专题、习题与参考文献汇总）。",
        "  PDF 另有卷首「版本与编写说明」「课程版使用说明」、安装、符号表、导论，以及后置附录与索引（约第 8,683–9,203 页），这些内容不在在线版内。",
        "",
        "## 版本记录",
        "",
        "| 阶段 / 版本 | 时间 | 内容 |",
        "|---|---|---|",
        "| v1.0.0 | 2026-12-16 | 21 篇 · 87 章 · 807 节；中文版 PDF 通过 GitHub Releases 提供（不入库） |",
        "| 第二阶段：Markdown 转换 | 2026-12 | 87 章正文转为 GitHub Markdown，公式、插图与 TikZ 图保留；见转换报告 |",
        "| 第三阶段：在线阅读站点 | 2026-12 | MkDocs Material + GitHub Pages 上线，含搜索、完整目录与参考文献 |",
        "| 第四阶段：Notebook 与配套资源 | %s | 87 章 Notebook、学习路线、知识图谱、架构图索引、经典论文表、公式速查、章节下载与勘误页 |" % stamp,
        "| 全面修订 | 2026-12-17 | 篇—章归属重排（62 章归位）与旧 URL 重定向、站点公式转义、勘误 Issue 启用、longtable/allowbreak/Mermaid/代码围栏清理、搜索索引瘦身、审计脚本与 CI 校验、覆盖范围声明 |",
        "",
        "更完整的变更记录（含每次提交对应的内容）见仓库根目录的",
        "[CHANGELOG.md](https://github.com/SIITW/d2l-extended/blob/main/CHANGELOG.md)；",
        "历史版本与发行物见 [Releases](https://github.com/SIITW/d2l-extended/releases)。",
        "",
        "## 许可与署名",
        "",
        "本书遵循原书与拓展内容的许可协议（详见 [LICENSE](https://github.com/SIITW/d2l-extended/blob/main/LICENSE) 与",
        "[NOTICE.md](https://github.com/SIITW/d2l-extended/blob/main/NOTICE.md)）。",
        "引用或转载时请保留原作者署名，并注明您所依据的版本（提交哈希或访问日期）。",
        "",
    ]
    with open(os.path.join(DOCS, "errata.md"), "w", encoding="utf-8") as fh:
        fh.write(_bt("\n".join(lines)))
    return len(lines)


def build_downloads():
    lines = [
        "# 章节独立下载与离线阅读",
        "",
        "除在线阅读外，本书支持多种**按章获取**的方式。原始 LaTeX 源码与整书 PDF 不进入 Git 仓库；在线版仅覆盖 87 章正文（不含 PDF 卷首与后置附录、索引）：",
        "整书 PDF 通过 GitHub Releases 提供，仓库内只保存由未分发的 LaTeX 生成的 Markdown 与资源文件。",
        "",
        "## 方式一：在线按章阅读（推荐）",
        "",
        "在 [完整目录](contents.md) 或左侧导航中进入任意一章；每章首页提供本章各节、数学专题、习题与参考文献的入口。",
        "在线阅读站点：<https://siitw.github.io/d2l-extended/>。",
        "",
        "## 方式二：按原始文件下载 Markdown",
        "",
        "每一章的 Markdown 位于 `docs/` 下按篇组织的目录中。例如第 1 章在",
        "[`docs/part01-foundations/chapter01/`](https://github.com/SIITW/d2l-extended/tree/main/docs/part01-foundations/chapter01)。",
        "在文件页面点击 **Raw** 即可下载单个 `.md`，或使用 GitHub 的 **Download ZIP** 下载整个仓库。",
        "若希望离线保持图片与跨章链接可用，建议整仓克隆（浅克隆即可）：",
        "",
        "~~~bash",
        "git clone --depth 1 https://github.com/SIITW/d2l-extended.git",
        "cd d2l-extended",
        "~~~",
        "",
        "## 方式三：按章打包成 ZIP（脚本导出）",
        "",
        "仓库提供 [`scripts/export_chapter.py`](https://github.com/SIITW/d2l-extended/blob/main/scripts/export_chapter.py)，",
        "把指定章节的 Markdown（含章首页、各节、数学专题、习题与本章参考文献）以及它们引用的图片打包成一个 ZIP。",
        "ZIP 保持仓库根相对路径（`docs/...` 与 `assets/...`），解压后 Markdown 中的相对图片链接可直接使用。",
        "",
        "~~~bash",
        "# 导出单章（章号 1–87），输出到 dist/chapters/",
        "python3 scripts/export_chapter.py --chapter 11",
        "",
        "# 一次导出全部 87 章",
        "python3 scripts/export_chapter.py --all",
        "~~~",
        "",
        "输出文件名为 `dist/chapters/d2l-extended-chapterNN.zip`。说明：",
        "",
        "- 导出的 ZIP **不提交到 Git**（已加入 `.gitignore`），请以脚本现场生成的结果为准；",
        "- 章内指向其他章的链接会原样保留，若只解压单章 ZIP，这些跨章链接会失效——需要全量离线时请使用方式二整仓克隆；",
        "- 每个 ZIP 根目录附带 `README.txt`，说明来源、许可与路径约定。",
        "",
        "## 方式四：整书 PDF",
        "",
        "整书 PDF 体积较大，**不纳入 Git 历史**，请从 GitHub Releases 下载：",
        "[v1.0.0 发行版](https://github.com/SIITW/d2l-extended/releases/tag/v1.0.0)（`D2L-Extended-v1.0.0-zh.pdf`，附 `SHA256SUMS` 校验文件）。",
        "原始 LaTeX 工程源码不随本仓库或 Releases 分发。在线 Markdown 版可能与本地 PDF 在排版、页码与后续修正上存在差异，引用时请注明版本或访问日期。",
        "",
        "## 方式五：配套 Notebook",
        "",
        "每章的 Jupyter Notebook 位于 [`notebooks/`](https://github.com/SIITW/d2l-extended/tree/main/notebooks)，按篇分目录组织：",
        "例如第 11 章对应 `notebooks/part03-sequences-attention/chapter11.ipynb`。索引与已知限制见",
        "[notebooks/README.md](https://github.com/SIITW/d2l-extended/blob/main/notebooks/README.md)。",
        "Notebook 由正文代码块自动生成、**未执行**，部分单元是依赖上下文的片段；运行前请安装 PyTorch 与 `d2l`，并准备相应数据集/GPU。",
        "",
        "## 各章导出命令索引",
        "",
        "| 章 | 标题 | 章首页 | 本地导出命令 |",
        "|---:|---|---|---|",
    ]
    for n in ORDER:
        c = CHAPTERS[n]
        lines.append("| %d | %s | [打开](%s/README.md) | `python3 scripts/export_chapter.py --chapter %d` |" % (
            n, c["title"], c["dir"], n))
    lines += [
        "",
        "> 提示：打包脚本会解析 `docs/contents.md` 获取每章包含的文件列表；若新增或调整章节结构，请同步修改目录。",
        "",
    ]
    with open(os.path.join(DOCS, "downloads.md"), "w", encoding="utf-8") as fh:
        fh.write(_bt("\n".join(lines)))
    return len(ORDER)


def main():
    os.makedirs(REF, exist_ok=True)
    build_learning_paths()
    build_knowledge_graph()
    build_architecture_index()
    n_papers, n_ch = build_classic_papers()
    build_math_cheatsheet()
    build_errata()
    n_dl = build_downloads()
    print("learning_paths: %d routes" % len(ROUTES))
    print("knowledge_graph: %d nodes, %d edges" % (len(CHAPTERS), sum(len(v) for v in PREREQS.values())))
    print("classic_papers: %d entries, cover %d chapters" % (n_papers, n_ch))
    print("downloads: %d chapters" % n_dl)
    print("done")


if __name__ == "__main__":
    main()
