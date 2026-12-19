#!/usr/bin/env python3
"""Lab 01: Byte-level BPE Tokenizer + Causal GQA with Incremental KV Cache.

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 10, 11, 28, and 30 of D2L Extended.
"""

from __future__ import annotations

import math
import random
from collections import Counter


# ---------------------------------------------------------------------------
# Part A: Byte-level BPE Tokenizer
# ---------------------------------------------------------------------------
class ByteBPE:
    def __init__(self) -> None:
        self.merges: list[tuple[tuple[int, int], int]] = []
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_once(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(ids)
        a, b = pair
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, num_merges: int = 32) -> None:
        ids = list(text.encode("utf-8"))
        self.merges.clear()
        self.vocab = {i: bytes([i]) for i in range(256)}
        for step in range(num_merges):
            counts = self._pair_counts(ids)
            if not counts:
                break
            best_pair, best_freq = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_freq < 2:
                break
            new_id = 256 + step
            ids = self._merge_once(ids, best_pair, new_id)
            self.merges.append((best_pair, new_id))
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for pair, new_id in self.merges:
            ids = self._merge_once(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8")


# ---------------------------------------------------------------------------
# Part B: Pure-Python Matrix Helpers + Causal Grouped-Query Attention (GQA)
# ---------------------------------------------------------------------------
Matrix = list[list[float]]


def matvec(mat: Matrix, vec: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, vec)) for row in mat]


def rand_matrix(rng: random.Random, rows: int, cols: int, scale: float = 0.25) -> Matrix:
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = math.fsum(exps)
    return [e / total for e in exps]


class CausalGQA:
    """Single-layer Causal Grouped-Query Attention (no batch dim, exact float64)."""

    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int, seed: int = 42) -> None:
        assert d_model % num_q_heads == 0
        assert num_q_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_q = num_q_heads
        self.num_kv = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.group_size = num_q_heads // num_kv_heads
        rng = random.Random(seed)
        self.wq = rand_matrix(rng, d_model, d_model)
        self.wk = rand_matrix(rng, num_kv_heads * self.head_dim, d_model)
        self.wv = rand_matrix(rng, num_kv_heads * self.head_dim, d_model)
        self.wo = rand_matrix(rng, d_model, d_model)

    def _split(self, vec: list[float], n_heads: int) -> list[list[float]]:
        dh = self.head_dim
        return [vec[h * dh : (h + 1) * dh] for h in range(n_heads)]

    def forward_full(self, xs: list[list[float]]) -> list[list[float]]:
        qs = [self._split(matvec(self.wq, x), self.num_q) for x in xs]
        ks = [self._split(matvec(self.wk, x), self.num_kv) for x in xs]
        vs = [self._split(matvec(self.wv, x), self.num_kv) for x in xs]
        scale = 1.0 / math.sqrt(self.head_dim)
        outs: list[list[float]] = []
        for t in range(len(xs)):
            concat: list[float] = []
            for h in range(self.num_q):
                kvh = h // self.group_size
                q_h = qs[t][h]
                scores = [
                    sum(a * b for a, b in zip(q_h, ks[j][kvh])) * scale
                    for j in range(t + 1)
                ]
                weights = softmax(scores)
                ctx = [
                    sum(weights[j] * vs[j][kvh][c] for j in range(t + 1))
                    for c in range(self.head_dim)
                ]
                concat.extend(ctx)
            outs.append(matvec(self.wo, concat))
        return outs

    def step_cached(
        self,
        x_t: list[float],
        k_cache: list[list[list[float]]],
        v_cache: list[list[list[float]]],
    ) -> list[float]:
        q_t = self._split(matvec(self.wq, x_t), self.num_q)
        k_t = self._split(matvec(self.wk, x_t), self.num_kv)
        v_t = self._split(matvec(self.wv, x_t), self.num_kv)
        k_cache.append(k_t)
        v_cache.append(v_t)
        seq_len = len(k_cache)
        scale = 1.0 / math.sqrt(self.head_dim)
        concat: list[float] = []
        for h in range(self.num_q):
            kvh = h // self.group_size
            q_h = q_t[h]
            scores = [
                sum(a * b for a, b in zip(q_h, k_cache[j][kvh])) * scale
                for j in range(seq_len)
            ]
            weights = softmax(scores)
            ctx = [
                sum(weights[j] * v_cache[j][kvh][c] for j in range(seq_len))
                for c in range(self.head_dim)
            ]
            concat.extend(ctx)
        return matvec(self.wo, concat)


def self_test() -> None:
    corpus = (
        "Transformer attention is all you need. "
        "Transformer KV cache accelerates autoregressive decoding. "
        "动手学深度学习：拓展与前沿。注意力机制与键值缓存。"
    )
    tok = ByteBPE()
    tok.train(corpus, num_merges=40)
    sample = "Transformer KV cache 动手学深度学习! 🚀"
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    assert decoded == sample, f"BPE round-trip mismatch: {decoded!r} != {sample!r}"
    raw_len = len(sample.encode("utf-8"))
    assert len(ids) < raw_len, f"Expected compression, got {len(ids)} >= {raw_len}"

    gqa = CausalGQA(d_model=16, num_q_heads=4, num_kv_heads=2, seed=7)
    rng = random.Random(123)
    seq_len = 10
    xs = [[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(seq_len)]
    full_out = gqa.forward_full(xs)

    k_cache: list[list[list[float]]] = []
    v_cache: list[list[list[float]]] = []
    inc_out = [gqa.step_cached(x_t, k_cache, v_cache) for x_t in xs]

    max_diff = max(
        abs(a - b)
        for row_a, row_b in zip(full_out, inc_out)
        for a, b in zip(row_a, row_b)
    )
    assert max_diff < 1e-12, f"KV cache mismatch: max_diff={max_diff}"

    # Verify strict causality: perturbing future token must not affect earlier output
    xs_perturbed = [list(x) for x in xs]
    xs_perturbed[-1] = [v + 10.0 for v in xs_perturbed[-1]]
    full_pert = gqa.forward_full(xs_perturbed)
    causal_diff = max(
        abs(a - b)
        for row_a, row_b in zip(full_out[:-1], full_pert[:-1])
        for a, b in zip(row_a, row_b)
    )
    assert causal_diff < 1e-12, f"Causality violated: {causal_diff}"

    print("[Lab 01 OK] Byte-BPE + Causal GQA KV Cache")
    print(f"  BPE merges: {len(tok.merges)}, sample bytes: {raw_len} -> tokens: {len(ids)} (lossless round-trip)")
    print(f"  GQA (H_q=4, H_kv=2, seq={seq_len}): max |full - cached| = {max_diff:.2e}, causal diff = {causal_diff:.2e}")


if __name__ == "__main__":
    self_test()
