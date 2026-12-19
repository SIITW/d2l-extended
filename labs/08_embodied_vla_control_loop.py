#!/usr/bin/env python3
"""Lab 08: 2D Embodied Control & Action Chunking (ACT / VLA Temporal Ensembling).

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 76-79 of D2L Extended.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

Action = tuple[float, float, int]  # (dx, dy, grip_cmd: 0=keep, 1=grasp, -1=release)


@dataclass
class SimConfig:
    obs_delay: int = 2          # camera + VLA inference latency in control steps
    sensor_noise: float = 0.42  # observation Gaussian noise std (cm)
    act_noise: float = 0.05     # actuator Gaussian noise std (cm/step)
    tray_shift: tuple[float, float] = (4.2, 2.2)  # mid-episode tray disturbance (cm)
    shift_step: int = 8         # step when tray is nudged mid-transport
    v_max: float = 1.5          # max gripper displacement per step (cm/step)
    grasp_radius: float = 1.45  # max gripper-to-block distance to grasp (cm)
    tray_radius: float = 1.50   # max block-to-tray distance for success (cm)
    max_steps: int = 60


@dataclass
class EnvState:
    gx: float
    gy: float
    bx: float
    by: float
    tx: float
    ty: float
    holding: bool = False
    released: bool = False
    step: int = 0


def clamp_step(dx: float, dy: float, v_max: float) -> tuple[float, float]:
    norm = math.hypot(dx, dy)
    if norm <= v_max or norm == 0.0:
        return dx, dy
    scale = v_max / norm
    return dx * scale, dy * scale


def plan_action_chunk(
    gx: float,
    gy: float,
    bx: float,
    by: float,
    tx: float,
    ty: float,
    holding: bool,
    released: bool,
    horizon: int,
    cfg: SimConfig,
    gain: float = 0.50,
) -> list[Action]:
    """Predict a coherent H-step pick-and-place action chunk via kinematic rollout."""
    chunk: list[Action] = []
    cx, cy = gx, gy
    hold = holding
    done = released

    for _ in range(horizon):
        if done:
            chunk.append((0.0, 0.0, 0))
            continue

        if not hold:
            dx_raw, dy_raw = (bx - cx) * gain, (by - cy) * gain
            dx, dy = clamp_step(dx_raw, dy_raw, cfg.v_max)
            nx, ny = cx + dx, cy + dy
            grip = 0
            if math.hypot(nx - bx, ny - by) <= 0.50 * cfg.grasp_radius:
                grip = 1
                hold = True
            chunk.append((dx, dy, grip))
            cx, cy = nx, ny
        else:
            dx_raw, dy_raw = (tx - cx) * gain, (ty - cy) * gain
            dx, dy = clamp_step(dx_raw, dy_raw, cfg.v_max)
            nx, ny = cx + dx, cy + dy
            grip = 0
            if math.hypot(nx - tx, ny - ty) <= 0.45 * cfg.tray_radius:
                grip = -1
                hold = False
                done = True
            chunk.append((dx, dy, grip))
            cx, cy = nx, ny

    return chunk


def forward_compensate_gripper(
    delayed_gx: float,
    delayed_gy: float,
    executed_actions: list[Action],
) -> tuple[float, float]:
    """Roll forward executed actions from delayed observation s_{t-d} to estimate s_t."""
    ex, ey = delayed_gx, delayed_gy
    for dx, dy, _ in executed_actions:
        ex += dx
        ey += dy
    return ex, ey


def temporal_ensemble_weights(ages: list[int], decay_m: float = 0.45) -> list[float]:
    """Normalized ACT-style exponential weights w(age) = exp(-m * age)."""
    raw = [math.exp(-decay_m * age) for age in ages]
    total = math.fsum(raw)
    return [w / total for w in raw]


def run_episode(
    controller: str,
    cfg: SimConfig,
    seed: int,
    chunk_horizon: int = 8,
    ensemble_decay: float = 0.45,
) -> dict[str, float | bool]:
    """Run one 2D tabletop pick-and-place episode under latency, noise, and disturbance."""
    assert controller in ("open_loop", "reactive_step", "chunking_ensemble")
    rng = random.Random(seed)

    # Randomized tabletop geometry per episode (identical across controllers for the same seed)
    state = EnvState(
        gx=2.0 + rng.uniform(-1.0, 1.0),
        gy=2.0 + rng.uniform(-1.0, 1.0),
        bx=8.5 + rng.uniform(-1.2, 1.2),
        by=4.5 + rng.uniform(-1.2, 1.2),
        tx=21.5 + rng.uniform(-1.2, 1.2),
        ty=5.5 + rng.uniform(-1.2, 1.2),
    )

    def observe() -> tuple[float, float, float, float, float, float, bool, bool]:
        s = cfg.sensor_noise
        return (
            state.gx + rng.gauss(0.0, s),
            state.gy + rng.gauss(0.0, s),
            state.bx + rng.gauss(0.0, s),
            state.by + rng.gauss(0.0, s),
            state.tx + rng.gauss(0.0, s),
            state.ty + rng.gauss(0.0, s),
            state.holding,
            state.released,
        )

    obs_queue: deque[tuple[float, float, float, float, float, float, bool, bool]] = deque()
    init_obs = observe()
    for _ in range(cfg.obs_delay + 1):
        obs_queue.append(init_obs)

    executed_history: list[Action] = []
    open_plan: list[Action] = []
    if controller == "open_loop":
        ogx, ogy, obx, oby, otx, oty, ohold, orel = init_obs
        open_plan = plan_action_chunk(ogx, ogy, obx, oby, otx, oty, ohold, orel, cfg.max_steps, cfg)

    # Prior-posterior state belief & ACT temporal ensembling buffer
    chunk_buffer: dict[int, list[tuple[int, Action]]] = {}
    est_gx, est_gy = init_obs[0], init_obs[1]
    est_holding = False
    est_released = False
    pos_gain = 0.25  # posterior correction weight (Chapter 76.5 prior + posterior filter)
    # Sliding window of recent tray/block frames (detects abrupt shifts immediately without lag)
    block_window: deque[tuple[float, float]] = deque([(init_obs[2], init_obs[3])], maxlen=4)
    tray_window: deque[tuple[float, float]] = deque([(init_obs[4], init_obs[5])], maxlen=4)

    tracking_errs: list[float] = []
    jerks: list[float] = []
    prev_disp = (0.0, 0.0)

    for t in range(cfg.max_steps):
        # Mid-episode disturbance: tray shifts while block is in transit
        if t == cfg.shift_step:
            state.tx += cfg.tray_shift[0]
            state.ty += cfg.tray_shift[1]

        delayed_obs = obs_queue.popleft()
        ogx, ogy, obx, oby, otx, oty, ohold, orel = delayed_obs

        if controller == "open_loop":
            action = open_plan[t]
        elif controller == "reactive_step":
            # Naive closed-loop reactive control: directly acts on delayed noisy observation
            action = plan_action_chunk(ogx, ogy, obx, oby, otx, oty, ohold, orel, 1, cfg)[0]
        else:
            # Step 1: World-model prior prediction + latency-compensated posterior correction
            if executed_history:
                last_dx, last_dy, _ = executed_history[-1]
                pred_gx, pred_gy = est_gx + last_dx, est_gy + last_dy
            else:
                pred_gx, pred_gy = est_gx, est_gy

            recent_cmds = executed_history[-cfg.obs_delay :] if cfg.obs_delay > 0 else []
            comp_gx, comp_gy = forward_compensate_gripper(ogx, ogy, recent_cmds)
            est_gx = (1.0 - pos_gain) * pred_gx + pos_gain * comp_gx
            est_gy = (1.0 - pos_gain) * pred_gy + pos_gain * comp_gy

            # Update short-window object beliefs; reset window on large disturbance jump
            if not ohold and not orel:
                block_window.append((obx, oby))
            prev_tx = math.fsum(p[0] for p in tray_window) / len(tray_window)
            prev_ty = math.fsum(p[1] for p in tray_window) / len(tray_window)
            if math.hypot(otx - prev_tx, oty - prev_ty) > 2.2:
                tray_window.clear()
                chunk_buffer.clear()  # invalidate stale pre-shift chunks upon large scene change
            tray_window.append((otx, oty))

            est_bx = math.fsum(p[0] for p in block_window) / len(block_window)
            est_by = math.fsum(p[1] for p in block_window) / len(block_window)
            est_tx = math.fsum(p[0] for p in tray_window) / len(tray_window)
            est_ty = math.fsum(p[1] for p in tray_window) / len(tray_window)

            # Reconcile discrete jaw belief with delayed ground-truth once in-flight cmds settle
            if t >= cfg.obs_delay and not any(a[2] != 0 for a in recent_cmds):
                est_holding = ohold
                est_released = orel

            # Step 2: Predict H-step Action Chunk and store overlapping predictions
            chunk = plan_action_chunk(
                est_gx, est_gy, est_bx, est_by, est_tx, est_ty,
                est_holding, est_released, chunk_horizon, cfg,
            )
            for k, act in enumerate(chunk):
                chunk_buffer.setdefault(t + k, []).append((t, act))

            # Step 3: ACT Temporal Ensembling over all overlapping chunks targeting step t
            preds = chunk_buffer.pop(t)
            ages = [t - t_pred for t_pred, _ in preds]
            ws = temporal_ensemble_weights(ages, decay_m=ensemble_decay)
            ens_dx = math.fsum(w * act[0] for w, (_, act) in zip(ws, preds))
            ens_dy = math.fsum(w * act[1] for w, (_, act) in zip(ws, preds))
            ens_dx, ens_dy = clamp_step(ens_dx, ens_dy, cfg.v_max)

            # Discrete jaw command based on latency-compensated next pose
            next_est_x, next_est_y = est_gx + ens_dx, est_gy + ens_dy
            grip_cmd = 0
            if not est_holding and not est_released:
                if math.hypot(next_est_x - est_bx, next_est_y - est_by) <= 0.50 * cfg.grasp_radius:
                    grip_cmd = 1
                    est_holding = True
            elif est_holding:
                if math.hypot(next_est_x - est_tx, next_est_y - est_ty) <= 0.45 * cfg.tray_radius:
                    grip_cmd = -1
                    est_holding = False
                    est_released = True

            action = (ens_dx, ens_dy, grip_cmd)

        # Execute clamped action on true 2D tabletop physics
        dx, dy = clamp_step(action[0], action[1], cfg.v_max)
        grip = action[2]
        executed_history.append((dx, dy, grip))

        if t > 0:
            jerks.append(math.hypot(dx - prev_disp[0], dy - prev_disp[1]))
        prev_disp = (dx, dy)

        state.gx += dx + rng.gauss(0.0, cfg.act_noise)
        state.gy += dy + rng.gauss(0.0, cfg.act_noise)
        if state.holding:
            state.bx, state.by = state.gx, state.gy

        if grip == 1 and not state.holding and not state.released:
            if math.hypot(state.gx - state.bx, state.gy - state.by) <= cfg.grasp_radius:
                state.holding = True
                state.bx, state.by = state.gx, state.gy
        elif grip == -1 and state.holding:
            state.holding = False
            state.released = True

        # Continuous remaining task distance (avoids artificial jump at grasp)
        if not state.holding and not state.released:
            rem = math.hypot(state.gx - state.bx, state.gy - state.by) + math.hypot(
                state.bx - state.tx, state.by - state.ty
            )
            tracking_errs.append(rem)
        else:
            tracking_errs.append(math.hypot(state.bx - state.tx, state.by - state.ty))

        state.step = t + 1
        obs_queue.append(observe())

    final_err = math.hypot(state.bx - state.tx, state.by - state.ty)
    success = (not state.holding) and (final_err <= cfg.tray_radius)
    return {
        "success": success,
        "final_err": final_err,
        "mean_tracking_err": math.fsum(tracking_errs) / len(tracking_errs),
        "mean_jerk": math.fsum(jerks) / max(1, len(jerks)),
    }


def evaluate_controller(controller: str, cfg: SimConfig, num_episodes: int = 40) -> dict[str, float]:
    results = [run_episode(controller, cfg, seed=1000 + i) for i in range(num_episodes)]
    n = len(results)
    return {
        "success_rate": sum(1 for r in results if r["success"]) / n,
        "mean_final_err": math.fsum(float(r["final_err"]) for r in results) / n,
        "mean_tracking_err": math.fsum(float(r["mean_tracking_err"]) for r in results) / n,
        "mean_jerk": math.fsum(float(r["mean_jerk"]) for r in results) / n,
    }


def self_test() -> None:
    # 1. Temporal ensembling weights invariant: normalized & strictly decaying with age
    ws = temporal_ensemble_weights([0, 1, 2, 3, 4], decay_m=0.45)
    assert abs(math.fsum(ws) - 1.0) < 1e-12
    assert all(ws[i] > ws[i + 1] for i in range(len(ws) - 1))

    # 2. Forward latency compensation invariant: exact recovery under zero process/sensor noise
    cmds: list[Action] = [(0.8, -0.3, 0), (1.1, 0.4, 0), (-0.2, 0.9, 1)]
    true_pos = (2.5 + 0.8 + 1.1 - 0.2, 1.0 - 0.3 + 0.4 + 0.9)
    est_pos = forward_compensate_gripper(2.5, 1.0, cmds)
    comp_err = math.hypot(est_pos[0] - true_pos[0], est_pos[1] - true_pos[1])
    assert comp_err < 1e-12, f"Forward compensation error: {comp_err}"

    # 3. Ideal-world sanity check (zero latency, zero noise, static tray): all controllers succeed 100%
    ideal_cfg = SimConfig(obs_delay=0, sensor_noise=0.0, act_noise=0.0, tray_shift=(0.0, 0.0))
    for ctrl in ("open_loop", "reactive_step", "chunking_ensemble"):
        res = evaluate_controller(ctrl, ideal_cfg, num_episodes=10)
        assert res["success_rate"] == 1.0, f"Ideal world failed for {ctrl}: {res}"

    # 4. Realistic disturbed world: latency (d=3) + sensor/actuator noise + mid-episode tray shift
    disturbed_cfg = SimConfig()
    m_open = evaluate_controller("open_loop", disturbed_cfg, num_episodes=40)
    m_react = evaluate_controller("reactive_step", disturbed_cfg, num_episodes=40)
    m_chunk = evaluate_controller("chunking_ensemble", disturbed_cfg, num_episodes=40)

    assert m_chunk["success_rate"] >= 0.90, f"Expected >=90% success for chunking+ensemble: {m_chunk}"
    assert m_chunk["success_rate"] > m_react["success_rate"] + 0.15, (m_chunk, m_react)
    assert m_chunk["success_rate"] > m_open["success_rate"] + 0.50, (m_chunk, m_open)
    assert m_chunk["mean_final_err"] < m_react["mean_final_err"], (m_chunk, m_react)
    assert m_chunk["mean_final_err"] < m_open["mean_final_err"], (m_chunk, m_open)
    assert m_chunk["mean_tracking_err"] < m_react["mean_tracking_err"], (m_chunk, m_react)
    assert m_chunk["mean_jerk"] < m_react["mean_jerk"], (m_chunk, m_react)

    print("[Lab 08 OK] 2D Embodied Control & Action Chunking (ACT/VLA Temporal Ensembling)")
    print(
        f"  Invariants: ensemble weight sum={math.fsum(ws):.12f}, "
        f"zero-noise latency compensation err={comp_err:.2e}, ideal-world success=100%"
    )
    print(
        f"  Disturbed 40-ep eval (delay={disturbed_cfg.obs_delay}, noise={disturbed_cfg.sensor_noise}cm, "
        f"tray_shift={disturbed_cfg.tray_shift}cm):"
    )
    print(
        f"    Open-Loop Single-Shot     -> success={m_open['success_rate']:5.1%}, "
        f"final_err={m_open['mean_final_err']:.2f}cm, track_err={m_open['mean_tracking_err']:.2f}cm, "
        f"jerk={m_open['mean_jerk']:.2f}"
    )
    print(
        f"    Closed-Loop Reactive      -> success={m_react['success_rate']:5.1%}, "
        f"final_err={m_react['mean_final_err']:.2f}cm, track_err={m_react['mean_tracking_err']:.2f}cm, "
        f"jerk={m_react['mean_jerk']:.2f}"
    )
    print(
        f"    Chunking + Temp Ensemble  -> success={m_chunk['success_rate']:5.1%}, "
        f"final_err={m_chunk['mean_final_err']:.2f}cm, track_err={m_chunk['mean_tracking_err']:.2f}cm, "
        f"jerk={m_chunk['mean_jerk']:.2f}"
    )


if __name__ == "__main__":
    self_test()
