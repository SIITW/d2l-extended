#!/usr/bin/env python3
"""Lab 02: Strict RLVR Verifier + GRPO / Leave-One-Out / DAPO Loss.

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 35, 36, and 44 of D2L Extended.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction


def parse_terminal_boxed(text: str) -> Fraction | None:
    """Parse exactly one terminal \\boxed{...} containing a rational number."""
    s = text.strip()
    if s.count(r"\boxed") != 1:
        return None
    body = s.split(r"\boxed", 1)[1].replace("\u2212", "-")
    m = re.fullmatch(r"\{([^{}]{1,32})\}", body)
    if m:
        x = m.group(1).strip()
        if re.fullmatch(r"-?[0-9]+/[1-9][0-9]*", x):
            return Fraction(x)
        int_part = r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
        if re.fullmatch(int_part + r"(?:\.[0-9]+)?", x):
            return Fraction(x.replace(",", ""))
        return None
    m_frac = re.fullmatch(r"\{\\frac\{(-?[0-9]{1,12})\}\{([1-9][0-9]{0,11})\}\}", body)
    if m_frac:
        return Fraction(int(m_frac.group(1)), int(m_frac.group(2)))
    return None


def verify_math(response: str, gold: Fraction) -> dict[str, object]:
    parsed = parse_terminal_boxed(response)
    parse_ok = parsed is not None
    correct = parse_ok and parsed == gold
    return {
        "parse_ok": parse_ok,
        "parsed": parsed,
        "reward": 1.0 if correct else 0.0,
    }


def group_advantages(rewards: list[float], mode: str = "grpo") -> list[float]:
    k = len(rewards)
    assert k >= 2 and mode in {"grpo", "center", "loo"}
    if min(rewards) == max(rewards):
        return [0.0] * k
    mu = math.fsum(rewards) / k
    centered = [r - mu for r in rewards]
    if mode == "grpo":
        std = math.sqrt(math.fsum(x * x for x in centered) / k)
        return [x / std for x in centered]
    if mode == "loo":
        scale = k / (k - 1)
        return [scale * x for x in centered]
    return centered


def dapo_filter_groups(groups: list[list[float]]) -> list[list[float]]:
    """Dynamic Sampling: drop zero-variance (all-pass or all-fail) prompt groups."""
    return [g for g in groups if min(g) != max(g)]


def clipped_surrogate_token_loss(
    log_pi: list[float],
    log_old: list[float],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float = 0.28,  # DAPO Clip-Higher asymmetry
) -> tuple[float, list[float]]:
    """Token-level clipped PPO/DAPO objective (returns negative mean surrogate loss)."""
    assert len(log_pi) == len(log_old) == len(advantages) and len(log_pi) > 0
    terms: list[float] = []
    for lp, lo, adv in zip(log_pi, log_old, advantages):
        ratio = math.exp(lp - lo)
        clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
        terms.append(min(ratio * adv, clipped * adv))
    loss = -math.fsum(terms) / len(terms)
    return loss, terms


def self_test() -> None:
    gold = Fraction(12, 1)
    cases = [
        (r"计算得 (3×8)/2 = 12，故 \boxed{12}", True, 1.0),
        (r"等价分数 \boxed{\frac{24}{2}}", True, 1.0),
        (r"小数写法 \boxed{12.0}", True, 1.0),
        (r"数值错误 \boxed{1,000}", True, 0.0),
        (r"多方框 \boxed{12} \boxed{12}", False, 0.0),
        (r"尾随解释 \boxed{12} 以上完毕", False, 0.0),
        (r"非单值 \boxed{12 或 13}", False, 0.0),
    ]
    for text, exp_parse, exp_rew in cases:
        res = verify_math(text, gold)
        assert res["parse_ok"] == exp_parse, (text, res)
        assert res["reward"] == exp_rew, (text, res)

    # GRPO group with 3 passes and 5 fails: exact analytic advantages + zero sum
    rewards = [1, 1, 1, 0, 0, 0, 0, 0]
    adv_grpo = group_advantages(rewards, mode="grpo")
    assert abs(math.fsum(adv_grpo)) < 1e-12
    assert abs(adv_grpo[0] - math.sqrt(5 / 3)) < 1e-12
    assert abs(adv_grpo[-1] + math.sqrt(3 / 5)) < 1e-12

    # Leave-one-out exact scaling vs centered
    adv_center = group_advantages(rewards, mode="center")
    adv_loo = group_advantages(rewards, mode="loo")
    assert abs(adv_loo[0] - (8 / 7) * adv_center[0]) < 1e-12

    # Dynamic sampling filters out all-0 and all-1 groups
    kept = dapo_filter_groups([[1, 1, 1], [0, 0, 0], [1, 0, 0, 1]])
    assert len(kept) == 1 and kept[0] == [1, 0, 0, 1]

    # DAPO Clip-Higher allows ratio up to 1.28 vs symmetric 1.20 for positive advantage
    sym_loss, sym_terms = clipped_surrogate_token_loss(
        [math.log(1.25)], [0.0], [1.0], eps_low=0.2, eps_high=0.2
    )
    dapo_loss, dapo_terms = clipped_surrogate_token_loss(
        [math.log(1.25)], [0.0], [1.0], eps_low=0.2, eps_high=0.28
    )
    assert abs(sym_terms[0] - 1.20) < 1e-12
    assert abs(dapo_terms[0] - 1.25) < 1e-12
    assert dapo_loss < sym_loss

    # Negative advantage still clips lower bound at 0.80
    _, neg_terms = clipped_surrogate_token_loss(
        [math.log(0.5)], [0.0], [-1.0], eps_low=0.2, eps_high=0.28
    )
    assert abs(neg_terms[0] - (-0.80)) < 1e-12

    print("[Lab 02 OK] Strict RLVR Verifier + GRPO/LOO/DAPO Loss")
    print(f"  Verifier cases passed: {len(cases)}/{len(cases)}")
    print(f"  GRPO (3/8 pass): pos_adv=+{adv_grpo[0]:.4f}, neg_adv={adv_grpo[-1]:.4f}, sum={math.fsum(adv_grpo):.2e}")
    print(f"  Dynamic sampling kept {len(kept)}/3 non-zero-variance groups")
    print(f"  Clip-Higher surrogate at ratio=1.25: PPO={sym_terms[0]:.2f} vs DAPO={dapo_terms[0]:.2f}")


if __name__ == "__main__":
    self_test()
