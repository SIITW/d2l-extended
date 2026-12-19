#!/usr/bin/env python3
"""Lab 04: Pure-Python Hybrid RAG Pipeline (BM25 + Hashed Dense + RRF + Eval).

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 29 and 42 of D2L Extended.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Mixed Latin word + CJK character bigram tokenizer (zero external libs)."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9_+\-]+", text)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def chunk_document(doc_id: str, text: str, window: int = 80, overlap: int = 20) -> list[dict[str, str]]:
    assert window > overlap >= 0
    chunks: list[dict[str, str]] = []
    step = window - overlap
    for i, start in enumerate(range(0, max(1, len(text)), step)):
        piece = text[start : start + window].strip()
        if piece:
            chunks.append({"chunk_id": f"{doc_id}#c{i}", "doc_id": doc_id, "text": piece})
        if start + window >= len(text):
            break
    return chunks


class BM25Index:
    def __init__(self, docs: list[dict[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(d["text"]) for d in docs]
        self.doc_lens = [len(t) for t in self.tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(docs))
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for toks in self.tokens:
            tf = Counter(toks)
            self.tfs.append(tf)
            for w in tf:
                self.df[w] += 1

    def score_all(self, query: str) -> list[tuple[int, float]]:
        q_toks = tokenize(query)
        n = len(self.docs)
        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self.tfs):
            dl = self.doc_lens[idx]
            s = 0.0
            for w in q_toks:
                f = tf.get(w, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avgdl))
                s += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((idx, s))
        return sorted(scores, key=lambda x: x[1], reverse=True)


class HashedDenseIndex:
    """Lightweight deterministic character 3-gram hashing embedding + cosine similarity."""

    def __init__(self, docs: list[dict[str, str]], dim: int = 128) -> None:
        self.docs = docs
        self.dim = dim
        self.vecs = [self._embed(d["text"]) for d in docs]

    def _embed(self, text: str) -> list[float]:
        s = re.sub(r"\s+", " ", text.lower()).strip()
        vec = [0.0] * self.dim
        grams = [s[i : i + 3] for i in range(max(1, len(s) - 2))]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 31) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def score_all(self, query: str) -> list[tuple[int, float]]:
        qv = self._embed(query)
        scores = [(i, sum(a * b for a, b in zip(qv, dv))) for i, dv in enumerate(self.vecs)]
        return sorted(scores, key=lambda x: x[1], reverse=True)


def rrf_fuse(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for rank_list in rankings:
        for rank, (doc_idx, _score) in enumerate(rank_list, 1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def evaluate(
    eval_set: list[tuple[str, str]],
    docs: list[dict[str, str]],
    rank_fn,
    top_k: int = 2,
) -> tuple[float, float]:
    hits = 0
    rr_sum = 0.0
    for query, gold_doc in eval_set:
        ranked_doc_ids = [docs[i]["doc_id"] for i, _ in rank_fn(query)]
        if gold_doc in ranked_doc_ids[:top_k]:
            hits += 1
        if gold_doc in ranked_doc_ids:
            rr_sum += 1.0 / (ranked_doc_ids.index(gold_doc) + 1)
    n = len(eval_set)
    return hits / n, rr_sum / n


def self_test() -> None:
    raw_docs = [
        ("kv_cache", "PagedAttention 将 KV Cache 拆成固定大小的物理块，消除显存碎片；RadixAttention 使用基数树实现前缀缓存复用。"),
        ("rlvr", "GRPO 通过同题采样多条回答计算组相对优势；DAPO 加入 Clip-Higher 和动态采样过滤零方差组，提升 RLVR 稳定性。"),
        ("rope", "RoPE 旋转位置编码通过复平面旋转把相对位置嵌入查询和键的内积，使注意力得分对全局平移保持不变。"),
        ("mcp", "MCP 模型上下文协议使用 JSON-RPC 2.0 发现和调用工具，包括 initialize、tools/list 与 tools/call 阶段。"),
        ("context", "上下文工程通过分层固定系统前缀提升 Prompt Caching 命中率，并使用观察掩码压缩早期冗长的工具返回日志。"),
        ("rag", "混合检索结合 BM25 精确关键词匹配与稠密向量语义相似，使用 RRF 倒排秩融合后送入重排器与引文归属。"),
    ]
    chunks: list[dict[str, str]] = []
    for doc_id, body in raw_docs:
        chunks.extend(chunk_document(doc_id, body, window=120, overlap=20))
    assert len(chunks) == len(raw_docs)

    bm25 = BM25Index(chunks)
    dense = HashedDenseIndex(chunks, dim=128)
    eval_set = [
        ("怎么避免 KV 显存碎片并复用前缀？", "kv_cache"),
        ("RLVR 中 Clip-Higher 和动态采样是什么算法？", "rlvr"),
        ("相对位置编码旋转查询键", "rope"),
        ("tools/list json-rpc 协议", "mcp"),
        ("如何压缩早期工具日志并保持前缀缓存？", "context"),
        ("BM25 和向量用什么融合？", "rag"),
    ]

    r_bm25, mrr_bm25 = evaluate(eval_set, chunks, bm25.score_all, top_k=1)
    r_dense, mrr_dense = evaluate(eval_set, chunks, dense.score_all, top_k=1)
    r_hyb, mrr_hyb = evaluate(
        eval_set, chunks, lambda q: rrf_fuse([bm25.score_all(q), dense.score_all(q)]), top_k=1
    )

    assert r_hyb >= max(r_bm25, r_dense) or mrr_hyb >= min(mrr_bm25, mrr_dense)
    assert r_hyb >= 5 / 6, f"Unexpectedly low hybrid Recall@1: {r_hyb}"

    # Grounded citation check
    top_idx, _ = rrf_fuse([bm25.score_all(eval_set[1][0]), dense.score_all(eval_set[1][0])])[0]
    cited = chunks[top_idx]
    assert cited["doc_id"] == "rlvr" and "DAPO" in cited["text"]

    print("[Lab 04 OK] Hybrid RAG Pipeline (BM25 + Hashed Dense + RRF)")
    print(f"  BM25   -> Recall@1={r_bm25:.3f}, MRR={mrr_bm25:.3f}")
    print(f"  Dense  -> Recall@1={r_dense:.3f}, MRR={mrr_dense:.3f}")
    print(f"  Hybrid -> Recall@1={r_hyb:.3f}, MRR={mrr_hyb:.3f}")
    print(f"  Citation grounding sample: [{cited['chunk_id']}] {cited['text'][:38]}...")


if __name__ == "__main__":
    self_test()
