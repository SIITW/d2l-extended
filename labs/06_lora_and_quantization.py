#!/usr/bin/env python3
"""Lab 06: Pure-Python LoRA Fine-Tuning & INT8/INT4 Per-Group Quantization.

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 34 and 37 of D2L Extended.
"""

from __future__ import annotations

import math
import random

Matrix = list[list[float]]


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------
def matvec(mat: Matrix, vec: list[float]) -> list[float]:
    return [math.fsum(a * b for a, b in zip(row, vec)) for row in mat]


def matmul(lhs: Matrix, rhs: Matrix) -> Matrix:
    cols = len(rhs[0])
    rhs_t = [[rhs[r][c] for r in range(len(rhs))] for c in range(cols)]
    return [
        [math.fsum(a * b for a, b in zip(row, col)) for col in rhs_t]
        for row in lhs
    ]


def mat_add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def mat_scale(a: Matrix, s: float) -> Matrix:
    return [[x * s for x in row] for row in a]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


# ---------------------------------------------------------------------------
# Part A: Low-Rank Adaptation (LoRA) — y = W0 x + (alpha / r) B A x
# ---------------------------------------------------------------------------
class LoRALinear:
    """Linear layer with frozen base weight W0 and trainable low-rank factors A, B."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int,
        alpha: float,
        seed: int = 42,
    ) -> None:
        assert d_in > 0 and d_out > 0 and 1 <= rank <= min(d_in, d_out)
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        rng = random.Random(seed)
        std = 1.0 / math.sqrt(d_in)
        self.w0: Matrix = [[rng.gauss(0.0, std) for _ in range(d_in)] for _ in range(d_out)]
        # Standard LoRA initialization: A ~ Gaussian, B = 0 -> delta W = B A = 0 at step 0
        self.a: Matrix = [[rng.gauss(0.0, std) for _ in range(d_in)] for _ in range(rank)]
        self.b: Matrix = zeros(d_out, rank)

    def param_counts(self) -> tuple[int, int]:
        trainable = self.rank * (self.d_in + self.d_out)
        frozen = self.d_out * self.d_in
        return trainable, frozen

    def base_forward(self, x: list[float]) -> list[float]:
        return matvec(self.w0, x)

    def forward(self, x: list[float]) -> list[float]:
        base = matvec(self.w0, x)
        low_rank = matvec(self.b, matvec(self.a, x))
        return [u + self.scale * v for u, v in zip(base, low_rank)]

    def merge_weights(self) -> Matrix:
        """Fold LoRA branch losslessly into base weight: W_merged = W0 + (alpha/r) B A."""
        delta_w = mat_scale(matmul(self.b, self.a), self.scale)
        return mat_add(self.w0, delta_w)

    def mse_loss(self, xs: list[list[float]], ys: list[list[float]]) -> float:
        total = 0.0
        for x, y in zip(xs, ys):
            pred = self.forward(x)
            total += 0.5 * math.fsum((p - t) ** 2 for p, t in zip(pred, y))
        return total / len(xs)

    def analytic_grads(
        self, xs: list[list[float]], ys: list[list[float]]
    ) -> tuple[Matrix, Matrix]:
        """Exact gradients dL/dA and dL/dB while keeping W0 strictly frozen."""
        n = len(xs)
        grad_a = zeros(self.rank, self.d_in)
        grad_b = zeros(self.d_out, self.rank)

        for x, y in zip(xs, ys):
            h = matvec(self.a, x)  # r
            pred = self.forward(x)  # d_out
            err = [(p - t) / n for p, t in zip(pred, y)]  # dL/dy_hat

            # dL/dB = scale * err @ h^T
            for i in range(self.d_out):
                ei = self.scale * err[i]
                for k in range(self.rank):
                    grad_b[i][k] += ei * h[k]

            # dL/dh = scale * B^T @ err
            grad_h = [
                self.scale * math.fsum(self.b[i][k] * err[i] for i in range(self.d_out))
                for k in range(self.rank)
            ]

            # dL/dA = grad_h @ x^T
            for k in range(self.rank):
                gk = grad_h[k]
                for j in range(self.d_in):
                    grad_a[k][j] += gk * x[j]

        return grad_a, grad_b

    def finite_diff_grads(
        self, xs: list[list[float]], ys: list[list[float]], eps: float = 1e-6
    ) -> tuple[Matrix, Matrix]:
        """Central finite-difference numerical check for dL/dA and dL/dB."""
        grad_a = zeros(self.rank, self.d_in)
        for k in range(self.rank):
            for j in range(self.d_in):
                orig = self.a[k][j]
                self.a[k][j] = orig + eps
                lp = self.mse_loss(xs, ys)
                self.a[k][j] = orig - eps
                lm = self.mse_loss(xs, ys)
                self.a[k][j] = orig
                grad_a[k][j] = (lp - lm) / (2.0 * eps)

        grad_b = zeros(self.d_out, self.rank)
        for i in range(self.d_out):
            for k in range(self.rank):
                orig = self.b[i][k]
                self.b[i][k] = orig + eps
                lp = self.mse_loss(xs, ys)
                self.b[i][k] = orig - eps
                lm = self.mse_loss(xs, ys)
                self.b[i][k] = orig
                grad_b[i][k] = (lp - lm) / (2.0 * eps)

        return grad_a, grad_b

    def sgd_step(self, xs: list[list[float]], ys: list[list[float]], lr: float) -> float:
        grad_a, grad_b = self.analytic_grads(xs, ys)
        for k in range(self.rank):
            for j in range(self.d_in):
                self.a[k][j] -= lr * grad_a[k][j]
        for i in range(self.d_out):
            for k in range(self.rank):
                self.b[i][k] -= lr * grad_b[i][k]
        return self.mse_loss(xs, ys)


# ---------------------------------------------------------------------------
# Part B: INT8 & INT4 Quantization — Per-Tensor vs Per-Group, Sym vs Asym
# ---------------------------------------------------------------------------
def quantize_symmetric(vals: list[float], bits: int) -> tuple[list[int], float, list[float]]:
    """Signed symmetric uniform quantization onto [-qmax, +qmax]."""
    assert bits in (4, 8)
    qmax = (1 << (bits - 1)) - 1  # INT8: 127, INT4: 7
    max_abs = max((abs(v) for v in vals), default=0.0)
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    qs = [max(-qmax, min(qmax, int(round(v / scale)))) for v in vals]
    deq = [q * scale for q in qs]
    return qs, scale, deq


def quantize_asymmetric(vals: list[float], bits: int) -> tuple[list[int], float, int, list[float]]:
    """Unsigned affine asymmetric quantization onto [0, 2^bits - 1] with exact zero-point."""
    assert bits in (4, 8)
    qmax = (1 << bits) - 1  # INT8: 255, INT4: 15
    v_min = min(0.0, min(vals))
    v_max = max(0.0, max(vals))
    span = v_max - v_min
    scale = span / qmax if span > 0.0 else 1.0
    zp = max(0, min(qmax, int(round(-v_min / scale))))
    qs = [max(0, min(qmax, int(round(v / scale)) + zp)) for v in vals]
    deq = [(q - zp) * scale for q in qs]
    return qs, scale, zp, deq


def quantization_metrics(orig: list[float], deq: list[float]) -> tuple[float, float]:
    mse = math.fsum((a - b) ** 2 for a, b in zip(orig, deq)) / len(orig)
    sig_power = math.fsum(a * a for a in orig) / len(orig)
    sqnr_db = 10.0 * math.log10(sig_power / max(mse, 1e-30))
    return mse, sqnr_db


def quantize_tensor(
    vals: list[float],
    bits: int,
    group_size: int | None = None,
    symmetric: bool = True,
) -> dict[str, object]:
    """Quantize a flat weight vector either per-tensor (group_size=None) or per-group."""
    n = len(vals)
    gs = n if group_size is None else group_size
    assert n % gs == 0, f"Tensor length {n} must be divisible by group_size {gs}"

    all_qs: list[int] = []
    all_deq: list[float] = []
    scales: list[float] = []
    zps: list[int] = []

    for start in range(0, n, gs):
        chunk = vals[start : start + gs]
        if symmetric:
            qs, sc, deq = quantize_symmetric(chunk, bits)
            zps.append(0)
        else:
            qs, sc, zp, deq = quantize_asymmetric(chunk, bits)
            zps.append(zp)
        all_qs.extend(qs)
        all_deq.extend(deq)
        scales.append(sc)

    mse, sqnr_db = quantization_metrics(vals, all_deq)
    # Effective bits/weight assuming FP16 scale (+ 8-bit integer zero-point for asymmetric)
    meta_bits = 16.0 if symmetric else 24.0
    eff_bits = bits + meta_bits / gs

    return {
        "bits": bits,
        "group_size": gs,
        "symmetric": symmetric,
        "qs": all_qs,
        "scales": scales,
        "zero_points": zps,
        "deq": all_deq,
        "mse": mse,
        "sqnr_db": sqnr_db,
        "effective_bits": eff_bits,
    }


def self_test() -> None:
    # -----------------------------------------------------------------------
    # Test A: Pure-Python LoRA — zero-init, analytic vs FD grad, frozen W0, merge
    # -----------------------------------------------------------------------
    d_in, d_out, rank, alpha = 16, 12, 2, 4.0
    lora = LoRALinear(d_in=d_in, d_out=d_out, rank=rank, alpha=alpha, seed=7)
    w0_snapshot = [row[:] for row in lora.w0]
    trainable, frozen = lora.param_counts()
    assert trainable == 56 and frozen == 192

    rng = random.Random(101)
    # Build a synthetic rank-2 adaptation target: y* = (W0 + B* A*) x
    true_a = [[rng.gauss(0.0, 0.5) for _ in range(d_in)] for _ in range(rank)]
    true_b = [[rng.gauss(0.0, 0.5) for _ in range(rank)] for _ in range(d_out)]
    w_star = mat_add(lora.w0, matmul(true_b, true_a))

    xs_train = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(24)]
    ys_train = [matvec(w_star, x) for x in xs_train]
    xs_test = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(8)]

    # 1. Zero-init identity equivalence: B=0 => LoRA forward == base W0 forward
    init_diff = max(
        abs(u - v)
        for x in xs_test
        for u, v in zip(lora.forward(x), lora.base_forward(x))
    )
    assert init_diff == 0.0, f"Expected exact zero-init identity, got {init_diff}"

    # At step 0 (B=0), dL/dA is identically zero while dL/dB is non-zero
    ga0, gb0 = lora.analytic_grads(xs_train, ys_train)
    assert max(abs(v) for row in ga0 for v in row) == 0.0
    assert max(abs(v) for row in gb0 for v in row) > 1e-3

    # 2. Take one SGD step so both A and B are active, then verify analytic == finite-diff
    init_loss = lora.mse_loss(xs_train, ys_train)
    lora.sgd_step(xs_train, ys_train, lr=0.05)

    ga, gb = lora.analytic_grads(xs_train, ys_train)
    fda, fdb = lora.finite_diff_grads(xs_train, ys_train, eps=1e-6)
    max_ga_err = max(abs(u - v) for ra, rf in zip(ga, fda) for u, v in zip(ra, rf))
    max_gb_err = max(abs(u - v) for rb, rf in zip(gb, fdb) for u, v in zip(rb, rf))
    max_grad_err = max(max_ga_err, max_gb_err)
    assert max_grad_err < 1e-7, f"Gradient check failed: {max_grad_err}"

    # 3. Continue training ONLY A and B while W0 stays frozen
    loss = init_loss
    for _ in range(119):
        loss = lora.sgd_step(xs_train, ys_train, lr=0.05)

    assert loss < 0.05 * init_loss, f"LoRA failed to converge: {init_loss:.4f} -> {loss:.4f}"
    assert lora.w0 == w0_snapshot, "Frozen base weight W0 was modified!"

    # 4. Lossless weight merge: W_merged x == W0 x + (alpha/r) B A x
    w_merged = lora.merge_weights()
    merge_diff = max(
        abs(u - v)
        for x in xs_test
        for u, v in zip(lora.forward(x), matvec(w_merged, x))
    )
    assert merge_diff < 1e-12, f"LoRA merge mismatch: {merge_diff}"

    # -----------------------------------------------------------------------
    # Test B: INT8 & INT4 Per-Tensor vs Per-Group Symmetric & Asymmetric Quantization
    # -----------------------------------------------------------------------
    q_rng = random.Random(2026)
    # 512 weights = 16 groups of 32 (32x16 matrix): mostly N(0, 0.25), with 2 channel outliers
    outlier_weights = [q_rng.gauss(0.0, 0.25) for _ in range(512)]
    outlier_weights[7] = 7.5
    outlier_weights[331] = -6.8

    q8_tensor = quantize_tensor(outlier_weights, bits=8, group_size=None, symmetric=True)
    q8_group = quantize_tensor(outlier_weights, bits=8, group_size=32, symmetric=True)
    q4_tensor = quantize_tensor(outlier_weights, bits=4, group_size=None, symmetric=True)
    q4_group_sym = quantize_tensor(outlier_weights, bits=4, group_size=32, symmetric=True)
    q4_group_asym = quantize_tensor(outlier_weights, bits=4, group_size=32, symmetric=False)

    # Bit-range invariants
    assert all(-127 <= q <= 127 for q in q8_tensor["qs"])
    assert all(-7 <= q <= 7 for q in q4_group_sym["qs"])
    assert all(0 <= q <= 15 for q in q4_group_asym["qs"])

    # Precision hierarchy: INT8 << INT4; per-group << per-tensor under outliers
    assert q8_tensor["mse"] < q4_tensor["mse"]
    assert q8_group["mse"] < q4_group_sym["mse"]

    ratio_int8 = q8_tensor["mse"] / q8_group["mse"]
    ratio_int4 = q4_tensor["mse"] / q4_group_sym["mse"]
    assert ratio_int8 > 7.0, f"Expected strong INT8 per-group MSE reduction, got {ratio_int8:.2f}x"
    assert ratio_int4 > 7.0, f"Expected strong INT4 per-group MSE reduction, got {ratio_int4:.2f}x"

    # Skewed/one-sided distribution: asymmetric quantization avoids wasting negative codes
    skewed = [abs(q_rng.gauss(0.0, 1.0)) + 0.2 for _ in range(128)]
    skewed[0] = -0.15
    q4_skew_sym = quantize_tensor(skewed, bits=4, group_size=None, symmetric=True)
    q4_skew_asym = quantize_tensor(skewed, bits=4, group_size=None, symmetric=False)
    skew_gain = q4_skew_sym["mse"] / q4_skew_asym["mse"]
    assert skew_gain > 2.5, f"Expected asymmetric INT4 to beat symmetric on skewed weights: {skew_gain:.2f}x"

    # Downstream matvec projection error: per-group INT4 vs per-tensor INT4 on 32x16 matrix
    w_mat = [outlier_weights[r * 16 : (r + 1) * 16] for r in range(32)]
    w_q4_t_flat = q4_tensor["deq"]
    w_q4_g_flat = q4_group_sym["deq"]
    w_q4_t = [w_q4_t_flat[r * 16 : (r + 1) * 16] for r in range(32)]
    w_q4_g = [w_q4_g_flat[r * 16 : (r + 1) * 16] for r in range(32)]

    probe_x = [q_rng.gauss(0.0, 1.0) for _ in range(16)]
    y_fp = matvec(w_mat, probe_x)
    y_t = matvec(w_q4_t, probe_x)
    y_g = matvec(w_q4_g, probe_x)
    err_t = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(y_fp, y_t)))
    err_g = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(y_fp, y_g)))
    assert err_g < 0.5 * err_t, f"Expected per-group INT4 matvec error < 0.5x per-tensor: {err_g:.4f} vs {err_t:.4f}"

    print("[Lab 06 OK] Pure-Python LoRA + INT8/INT4 Per-Group Quantization")
    print(
        f"  LoRA (16->12, r={rank}, alpha={alpha:g}): trainable={trainable}/{frozen} "
        f"({100.0 * trainable / frozen:.1f}%), zero-init diff={init_diff:.2e}, "
        f"grad check={max_grad_err:.2e}"
    )
    print(
        f"  LoRA training (120 steps, W0 frozen): loss {init_loss:.4f} -> {loss:.4f}, "
        f"merge max diff={merge_diff:.2e}"
    )
    print(
        f"  Outlier weights INT8 MSE: per-tensor={q8_tensor['mse']:.2e} vs "
        f"per-group(g=32)={q8_group['mse']:.2e} ({ratio_int8:.1f}x reduction)"
    )
    print(
        f"  Outlier weights INT4 MSE: per-tensor={q4_tensor['mse']:.2e} (SQNR={q4_tensor['sqnr_db']:.1f} dB) vs "
        f"per-group(g=32)={q4_group_sym['mse']:.2e} (SQNR={q4_group_sym['sqnr_db']:.1f} dB, "
        f"{ratio_int4:.1f}x reduction, {q4_group_sym['effective_bits']:.2f} eff bits)"
    )
    print(
        f"  Skewed weights INT4 MSE: symmetric={q4_skew_sym['mse']:.2e} vs "
        f"asymmetric={q4_skew_asym['mse']:.2e} ({skew_gain:.1f}x reduction); "
        f"matvec L2 err {err_t:.3f} -> {err_g:.3f}"
    )


if __name__ == "__main__":
    self_test()
