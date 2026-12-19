#!/usr/bin/env python3
"""Lab 07: Agentic RL Multi-Turn Tool Loss Masking + On-Policy Distillation (OPD).

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 35, 36, and 41 of D2L Extended.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Shared Probability Helpers
# ---------------------------------------------------------------------------
def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = math.fsum(exps)
    return [e / total for e in exps]


def log_softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    lse = m + math.log(math.fsum(math.exp(z - m) for z in logits))
    return [z - lse for z in logits]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Part A: Multi-Turn Agentic RL Trajectory Loss Masking
# ---------------------------------------------------------------------------
@dataclass
class TrajectoryStep:
    role: str  # "prompt" | "assistant" | "tool"
    text: str
    token_id: int
    logits: list[float]

    @property
    def loss_mask(self) -> int:
        """Only assistant-generated tokens receive policy gradient (mask=1)."""
        return 1 if self.role == "assistant" else 0


def trajectory_pg_loss_and_grads(
    steps: list[TrajectoryStep],
    advantage: float,
    mask_tool_obs: bool = True,
) -> tuple[float, list[list[float]], int]:
    """Compute token-mean policy gradient surrogate loss and exact dL/d(logits).

    When mask_tool_obs=True:  prompt -> 0, assistant -> 1, tool -> 0.
    When mask_tool_obs=False: prompt -> 0, assistant -> 1, tool -> 1 (classic bug!).
    """
    weights: list[int] = []
    for st in steps:
        if st.role == "assistant":
            weights.append(1)
        elif st.role == "tool":
            weights.append(0 if mask_tool_obs else 1)
        else:
            weights.append(0)

    active = sum(weights)
    assert active > 0
    total_loss = 0.0
    grads: list[list[float]] = []

    for st, w in zip(steps, weights):
        v = len(st.logits)
        if w == 0:
            grads.append([0.0] * v)
            continue
        lps = log_softmax(st.logits)
        probs = [math.exp(lp) for lp in lps]
        total_loss += -(advantage / active) * lps[st.token_id]
        # d/dz_k [-(A/active) * log softmax(z)_{y}] = -(A/active) * (1[k==y] - p_k)
        g = [-(advantage / active) * ((1.0 if k == st.token_id else 0.0) - probs[k]) for k in range(v)]
        grads.append(g)

    return total_loss, grads, active


def exact_two_turn_tool_mdp(
    alpha: list[float],
    beta: list[float],
    gamma: float,
    hit_rates: tuple[float, float, float] = (0.9, 0.6, 0.3),
) -> dict[str, object]:
    """Exact 12-leaf enumeration of a 2-turn tool-use MDP (Chapter 41.4.2).

    Turn 1 (assistant): choose query j in {0, 1, 2} with softmax(alpha).
    Env observation:    tool returns hit o in {0, 1} with fixed P_env(o | j).
    Turn 2 (assistant): choose answer a in {0, 1} with sigmoid(beta[o]), reward R = a.
    gamma is an auxiliary logit predicting o=1; since env produces o, true dJ/dgamma == 0.
    """
    pi_q = softmax(alpha)
    v_ans = [sigmoid(b) for b in beta]
    p_obs_model = sigmoid(gamma)

    expected_reward = 0.0
    grad_alpha = [0.0] * 3
    grad_beta = [0.0] * 2
    grad_gamma_masked = 0.0
    grad_gamma_unmasked = 0.0

    for j in range(3):
        for o in (0, 1):
            p_env = hit_rates[j] if o == 1 else (1.0 - hit_rates[j])
            for a in (0, 1):
                p_ans = v_ans[o] if a == 1 else (1.0 - v_ans[o])
                path_prob = pi_q[j] * p_env * p_ans
                r = float(a)
                expected_reward += path_prob * r

                # Assistant Turn 1 score: d log pi(j) / d alpha_i = 1[i==j] - pi_q[i]
                for i in range(3):
                    grad_alpha[i] += path_prob * r * ((1.0 if i == j else 0.0) - pi_q[i])
                # Assistant Turn 2 score: d log pi(a|o) / d beta_o = a - v_ans[o]
                grad_beta[o] += path_prob * r * (a - v_ans[o])
                # Tool observation score (MUST be masked out -> 0; unmasked -> spurious bias!)
                grad_gamma_unmasked += path_prob * r * (o - p_obs_model)

    return {
        "expected_reward": expected_reward,
        "grad_alpha": grad_alpha,
        "grad_beta": grad_beta,
        "grad_gamma_masked": grad_gamma_masked,
        "grad_gamma_unmasked": grad_gamma_unmasked,
    }


# ---------------------------------------------------------------------------
# Part B: On-Policy Distillation (OPD / OPSD) — Dense Reverse-KL vs Sparse RLVR
# ---------------------------------------------------------------------------
def opd_token_signals(
    teacher_logps: list[float],
    student_logps: list[float],
    loss_mask: list[int],
) -> tuple[list[float], list[float], float]:
    """Compute masked per-token reverse-KL reward r_t and return-to-go G_t (Eq. 36.4).

    r_t = m_t * (log P_teacher(y_t | h_t) - log Q_student(y_t | h_t))
    G_t = sum_{u >= t} r_u  (on active tokens; 0 on masked tokens)
    masked_rev_kl = -sum_t r_t = sum_{t: m_t=1} (log Q - log P)
    """
    assert len(teacher_logps) == len(student_logps) == len(loss_mask)
    rewards = [
        (tp - sp) if m == 1 else 0.0
        for tp, sp, m in zip(teacher_logps, student_logps, loss_mask)
    ]
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running += rewards[t]
        returns[t] = running if loss_mask[t] == 1 else 0.0
    masked_rev_kl = -math.fsum(rewards)
    return rewards, returns, masked_rev_kl


class AutoregressiveTreeOPD:
    """Two-assistant-step + interleaved tool-observation tree for exact & sampled OPD.

    Sequence structure:
      t=0 (assistant, mask=1): pick token y0 in {0, 1, 2} from student logits theta0
      t=1 (tool obs,  mask=0): env returns obs o in {0, 1} with fixed P_env(o | y0)
      t=2 (assistant, mask=1): pick token y2 in {0, 1, 2} from student logits theta2[y0, o]
    """

    def __init__(self) -> None:
        self.vocab = 3
        self.p_env_hit = (0.85, 0.50, 0.15)  # fixed environment transition P_env(o=1 | y0)

        # Frozen privileged teacher logits (prefers y0=0 -> then y2=2 when hit, y2=1 when miss)
        self.teacher_t0 = [2.2, 0.2, -1.0]
        self.teacher_t2 = {
            (0, 1): [-1.2, 0.1, 2.5],
            (0, 0): [-0.5, 2.0, -0.8],
            (1, 1): [0.0, 2.1, -0.6],
            (1, 0): [1.8, -0.4, -0.9],
            (2, 1): [0.3, 1.5, -0.7],
            (2, 0): [1.9, -0.2, -1.1],
        }
        # Deliberately mismatched dummy logits on the masked tool position (must be ignored!)
        self.teacher_tool_logits = [3.0, -3.0]

        # Trainable student logits (starts miscalibrated: prefers suboptimal y0=2)
        self.student_t0 = [-0.6, 0.1, 1.1]
        self.student_t2 = {
            (y0, o): [0.4, -0.2, -0.3]
            for y0 in range(self.vocab)
            for o in (0, 1)
        }
        self.student_tool_logits = [-2.5, 2.5]

    def teacher_gold_prob(self) -> float:
        p0 = softmax(self.teacher_t0)[0]
        p2 = softmax(self.teacher_t2[(0, 1)])[2]
        return p0 * self.p_env_hit[0] * p2

    def exact_masked_reverse_kl(self) -> tuple[float, float]:
        """Exact E_{Q}[sum_{t: m_t=1} (log Q - log P)] and probability of gold path (y0=0, o=1, y2=2)."""
        lp_t0 = log_softmax(self.teacher_t0)
        lq_t0 = log_softmax(self.student_t0)
        q_t0 = [math.exp(x) for x in lq_t0]

        kl = 0.0
        gold_prob = 0.0
        for y0 in range(self.vocab):
            for o in (0, 1):
                p_env = self.p_env_hit[y0] if o == 1 else (1.0 - self.p_env_hit[y0])
                lp_t2 = log_softmax(self.teacher_t2[(y0, o)])
                lq_t2 = log_softmax(self.student_t2[(y0, o)])
                q_t2 = [math.exp(x) for x in lq_t2]
                for y2 in range(self.vocab):
                    w = q_t0[y0] * p_env * q_t2[y2]
                    kl += w * ((lq_t0[y0] - lp_t0[y0]) + (lq_t2[y2] - lp_t2[y2]))
                    if y0 == 0 and o == 1 and y2 == 2:
                        gold_prob += w
        return kl, gold_prob

    def exact_opd_gradient(self) -> tuple[list[float], dict[tuple[int, int], list[float]], list[float]]:
        """Exact gradient of J = -D_KL_masked(Q || P) using Eq. (36.4) return-to-go G_t."""
        lp_t0 = log_softmax(self.teacher_t0)
        lq_t0 = log_softmax(self.student_t0)
        q_t0 = [math.exp(x) for x in lq_t0]

        g_t0 = [0.0] * self.vocab
        g_t2 = {(y0, o): [0.0] * self.vocab for y0 in range(self.vocab) for o in (0, 1)}
        g_tool = [0.0, 0.0]  # mask=0 => strictly zero

        for y0 in range(self.vocab):
            for o in (0, 1):
                p_env = self.p_env_hit[y0] if o == 1 else (1.0 - self.p_env_hit[y0])
                lp_t2 = log_softmax(self.teacher_t2[(y0, o)])
                lq_t2 = log_softmax(self.student_t2[(y0, o)])
                q_t2 = [math.exp(x) for x in lq_t2]
                for y2 in range(self.vocab):
                    w = q_t0[y0] * p_env * q_t2[y2]
                    _, returns, _ = opd_token_signals(
                        [lp_t0[y0], log_softmax(self.teacher_tool_logits)[o], lp_t2[y2]],
                        [lq_t0[y0], log_softmax(self.student_tool_logits)[o], lq_t2[y2]],
                        loss_mask=[1, 0, 1],
                    )
                    g0_ret, _, g2_ret = returns
                    for k in range(self.vocab):
                        g_t0[k] += w * g0_ret * ((1.0 if k == y0 else 0.0) - q_t0[k])
                        g_t2[(y0, o)][k] += w * g2_ret * ((1.0 if k == y2 else 0.0) - q_t2[k])

        return g_t0, g_t2, g_tool

    def sample_and_update_opd(self, rng: random.Random, batch_size: int, lr: float) -> float:
        """One on-policy OPD step: sample trajectories from student Q, score with teacher P."""
        lp_t0 = log_softmax(self.teacher_t0)
        lq_t0 = log_softmax(self.student_t0)
        q_t0 = [math.exp(x) for x in lq_t0]

        trajs: list[tuple[int, int, int, float, float]] = []
        for _ in range(batch_size):
            # Sample y0 ~ Q_student
            u0 = rng.random()
            y0 = 0 if u0 < q_t0[0] else (1 if u0 < q_t0[0] + q_t0[1] else 2)
            # Sample environment observation o ~ P_env(. | y0)
            o = 1 if rng.random() < self.p_env_hit[y0] else 0
            # Sample y2 ~ Q_student(. | y0, o)
            lq_t2 = log_softmax(self.student_t2[(y0, o)])
            q_t2 = [math.exp(x) for x in lq_t2]
            u2 = rng.random()
            y2 = 0 if u2 < q_t2[0] else (1 if u2 < q_t2[0] + q_t2[1] else 2)

            lp_t2 = log_softmax(self.teacher_t2[(y0, o)])
            _, returns, _ = opd_token_signals(
                [lp_t0[y0], log_softmax(self.teacher_tool_logits)[o], lp_t2[y2]],
                [lq_t0[y0], log_softmax(self.student_tool_logits)[o], lq_t2[y2]],
                loss_mask=[1, 0, 1],
            )
            trajs.append((y0, o, y2, returns[0], returns[2]))

        # Variance-reducing batch baselines
        b0 = math.fsum(t[3] for t in trajs) / batch_size
        b2_by_ctx: dict[tuple[int, int], list[float]] = {}
        for y0, o, _, _, g2 in trajs:
            b2_by_ctx.setdefault((y0, o), []).append(g2)
        b2_mean = {ctx: math.fsum(vs) / len(vs) for ctx, vs in b2_by_ctx.items()}

        g_t0 = [0.0] * self.vocab
        g_t2 = {(y0, o): [0.0] * self.vocab for y0 in range(self.vocab) for o in (0, 1)}
        for y0, o, y2, g0_ret, g2_ret in trajs:
            adv0 = g0_ret - b0
            adv2 = g2_ret - b2_mean[(y0, o)]
            q_t2 = softmax(self.student_t2[(y0, o)])
            for k in range(self.vocab):
                g_t0[k] += (adv0 / batch_size) * ((1.0 if k == y0 else 0.0) - q_t0[k])
                g_t2[(y0, o)][k] += (adv2 / batch_size) * ((1.0 if k == y2 else 0.0) - q_t2[k])

        # Ascent on J = -D_KL(Q || P); note student_tool_logits is NEVER updated (mask=0)
        for k in range(self.vocab):
            self.student_t0[k] += lr * g_t0[k]
        for ctx in g_t2:
            for k in range(self.vocab):
                self.student_t2[ctx][k] += lr * g_t2[ctx][k]

        kl, _ = self.exact_masked_reverse_kl()
        return kl


def self_test() -> None:
    # -----------------------------------------------------------------------
    # Test A1: Multi-turn Agentic trajectory loss masking + zero-mask invariance
    # -----------------------------------------------------------------------
    steps = [
        TrajectoryStep("prompt", "<user> B17*28?", 0, [0.5, -0.2, 0.1, 0.0]),
        TrajectoryStep("assistant", "<think>lookup", 1, [0.2, 1.1, -0.3, 0.0]),
        TrajectoryStep("assistant", "B17", 2, [-0.1, 0.3, 0.9, -0.4]),
        TrajectoryStep("tool", "<obs>317</obs>", 3, [0.4, -0.5, 0.2, 1.2]),
        TrajectoryStep("assistant", "<call>mul", 1, [0.1, 0.8, 0.2, -0.3]),
        TrajectoryStep("tool", "<obs>8876</obs>", 2, [-0.8, 0.6, 0.7, 0.1]),
        TrajectoryStep("assistant", "<ans>8876", 0, [1.4, -0.2, 0.0, -0.5]),
    ]
    assert [s.loss_mask for s in steps] == [0, 1, 1, 0, 1, 0, 1]

    loss_masked, grads_masked, active_m = trajectory_pg_loss_and_grads(steps, advantage=1.0, mask_tool_obs=True)
    loss_buggy, grads_buggy, active_b = trajectory_pg_loss_and_grads(steps, advantage=1.0, mask_tool_obs=False)
    assert active_m == 4 and active_b == 6

    # Prompt & tool tokens MUST have strictly 0.0 gradient; assistant tokens MUST have non-zero gradient
    tool_grad_max = 0.0
    asst_grad_min = float("inf")
    for st, g in zip(steps, grads_masked):
        g_max = max(abs(x) for x in g)
        if st.loss_mask == 0:
            tool_grad_max = max(tool_grad_max, g_max)
        else:
            asst_grad_min = min(asst_grad_min, g_max)
    assert tool_grad_max == 0.0, f"Masked token leaked gradient: {tool_grad_max}"
    assert asst_grad_min > 1e-2

    # Unmasked bug check: tool tokens erroneously receive non-zero policy gradient!
    buggy_tool_grad = max(
        abs(x) for st, g in zip(steps, grads_buggy) if st.role == "tool" for x in g
    )
    assert buggy_tool_grad > 1e-2

    # Zero-mask invariance: wildly perturbing tool logits cannot affect masked loss or assistant grads
    steps_pert = [
        TrajectoryStep(
            st.role,
            st.text,
            st.token_id,
            [z + (15.0 if idx % 2 == 0 else -12.0) for idx, z in enumerate(st.logits)]
            if st.loss_mask == 0
            else list(st.logits),
        )
        for st in steps
    ]
    loss_pert, grads_pert, _ = trajectory_pg_loss_and_grads(steps_pert, advantage=1.0, mask_tool_obs=True)
    assert abs(loss_pert - loss_masked) == 0.0
    max_asst_diff = max(
        abs(a - b)
        for ga, gb in zip(grads_masked, grads_pert)
        for a, b in zip(ga, gb)
    )
    assert max_asst_diff == 0.0

    # -----------------------------------------------------------------------
    # Test A2: Exact 12-path tool-use MDP (Chapter 41.4.2)
    # -----------------------------------------------------------------------
    alpha = [0.0, 0.0, 0.0]
    beta = [math.log(0.2 / 0.8), math.log(0.8 / 0.2)]
    gamma = 0.0
    mdp = exact_two_turn_tool_mdp(alpha, beta, gamma)
    assert abs(mdp["expected_reward"] - 0.56) < 1e-12
    for got, exp in zip(mdp["grad_alpha"], [0.06, 0.0, -0.06]):
        assert abs(got - exp) < 1e-12
    for got, exp in zip(mdp["grad_beta"], [0.064, 0.096]):
        assert abs(got - exp) < 1e-12
    assert mdp["grad_gamma_masked"] == 0.0
    assert abs(mdp["grad_gamma_unmasked"] - 0.20) < 1e-12

    # -----------------------------------------------------------------------
    # Test B1: Dense Token-Level OPD Reverse-KL vs Sparse Terminal Binary Reward
    # -----------------------------------------------------------------------
    # Trajectory: 2 valid early steps, 1 masked tool obs, 1 arithmetic slip (t=3), 1 wrong conclusion
    roles = ["assistant", "assistant", "tool", "assistant", "assistant"]
    mask = [1 if r == "assistant" else 0 for r in roles]
    teacher_probs = [0.80, 0.75, 0.90, 0.04, 0.08]
    student_probs = [0.70, 0.65, 0.05, 0.60, 0.55]
    r_opd, g_opd, kl_val = opd_token_signals(
        [math.log(p) for p in teacher_probs],
        [math.log(q) for q in student_probs],
        mask,
    )
    # Sparse binary RLVR (terminal R=0, group baseline b=0.5 => uniform -0.5 on every assistant token)
    sparse_adv = [-0.5 if m == 1 else 0.0 for m in mask]

    # OPD rewards valid early steps (>0), zeroes masked tool token (==0), pinpoints mistake at t=3 (<<0)
    assert r_opd[0] > 0.0 and r_opd[1] > 0.0
    assert r_opd[2] == 0.0 and g_opd[2] == 0.0
    assert r_opd[3] < -2.5 and r_opd[3] < r_opd[4] < 0.0
    assert sparse_adv[0] == sparse_adv[3] == -0.5  # sparse reward cannot distinguish good vs bad tokens

    # OPD zero-mask invariance under extreme perturbation on tool observation log-probs
    r_opd_p, g_opd_p, kl_val_p = opd_token_signals(
        [math.log(p) for p in [0.80, 0.75, 0.001, 0.04, 0.08]],
        [math.log(q) for q in [0.70, 0.65, 0.999, 0.60, 0.55]],
        mask,
    )
    assert r_opd_p == r_opd and g_opd_p == g_opd and kl_val_p == kl_val

    # -----------------------------------------------------------------------
    # Test B2: Exact Reverse-KL Gradient Check + On-Policy Student Distillation Loop
    # -----------------------------------------------------------------------
    opd = AutoregressiveTreeOPD()
    kl_before, gold_before = opd.exact_masked_reverse_kl()
    assert kl_before > 0.5

    # Verify exact OPD Eq. (36.4) gradient matches finite-difference of -D_KL_masked(Q || P)
    g_t0, g_t2, g_tool = opd.exact_opd_gradient()
    assert g_tool == [0.0, 0.0]
    eps = 1e-6
    max_opd_grad_err = 0.0
    for k in range(opd.vocab):
        orig = opd.student_t0[k]
        opd.student_t0[k] = orig + eps
        kl_p, _ = opd.exact_masked_reverse_kl()
        opd.student_t0[k] = orig - eps
        kl_m, _ = opd.exact_masked_reverse_kl()
        opd.student_t0[k] = orig
        fd = -(kl_p - kl_m) / (2.0 * eps)  # d(-KL)/d(theta)
        max_opd_grad_err = max(max_opd_grad_err, abs(g_t0[k] - fd))
    assert max_opd_grad_err < 1e-7, f"OPD reverse-KL gradient check failed: {max_opd_grad_err}"

    # Train student on student-sampled (on-policy!) trajectories
    tool_logits_before = list(opd.student_tool_logits)
    rng = random.Random(2026)
    for _ in range(180):
        opd.sample_and_update_opd(rng, batch_size=64, lr=0.45)

    kl_after, gold_after = opd.exact_masked_reverse_kl()
    teacher_gold = opd.teacher_gold_prob()
    assert kl_after < 0.08 * kl_before, f"OPD failed to reduce reverse-KL: {kl_before:.4f} -> {kl_after:.4f}"
    assert gold_after > 0.60 and gold_after > gold_before + 0.45
    assert opd.student_tool_logits == tool_logits_before, "Masked tool logits were modified!"

    print("[Lab 07 OK] Agentic RL Tool Loss Masking + On-Policy Distillation (OPD)")
    print(
        f"  Multi-turn masking: active={active_m}/{len(steps)} assistant tokens, "
        f"max |grad(mask=0)|={tool_grad_max:.1e}, mask-invariance diff={max_asst_diff:.1e}"
    )
    print(
        f"  12-path tool MDP (Ch 41.4.2): E[R]={mdp['expected_reward']:.2f}, "
        f"masked dJ/dgamma={mdp['grad_gamma_masked']:.2f} vs unmasked spurious={mdp['grad_gamma_unmasked']:+.2f}"
    )
    print(
        f"  Credit assignment (wrong rollout): Sparse RLVR=[{sparse_adv[0]:+.2f}, {sparse_adv[1]:+.2f}, mask, "
        f"{sparse_adv[3]:+.2f}, {sparse_adv[4]:+.2f}] vs OPD r_t=[{r_opd[0]:+.2f}, {r_opd[1]:+.2f}, 0.00, "
        f"{r_opd[3]:+.2f}, {r_opd[4]:+.2f}]"
    )
    print(
        f"  On-Policy Distillation (180 student-sampled steps, grad check={max_opd_grad_err:.2e}): "
        f"reverse-KL {kl_before:.3f} -> {kl_after:.3f}, "
        f"gold-path prob {gold_before:.1%} -> {gold_after:.1%} (teacher {teacher_gold:.1%})"
    )


if __name__ == "__main__":
    self_test()
