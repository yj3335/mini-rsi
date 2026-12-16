"""Speedrun reward (plan §3.10, ADR-007): a pure function of one evaluation result.

How it works:
- Failures get graded penalties: no parse / static violation −1.0, SEARCH didn't apply −0.8,
  crash / timeout / no result / implausible −0.5.
- A run that finishes gets `x = s·(T_v − T)/T_v` (10% faster than the start variant → x = 1) and a soft
  accuracy gate `g = sigmoid((A − τ)/σ_A)`. Speedups count only while accuracy holds (`x·g`), slowdowns
  always cost (`x`), and lost accuracy costs `κ·(1 − g)`. The sum is soft-clipped with `2·tanh(z/2)`.
- τ and σ_A come from E1 and are frozen with the other constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

PARSE_FAIL = {"no_blocks", "too_many_blocks", "too_large", "empty_search", "static_violation", "syntax_error"}
APPLY_FAIL = {"no_match", "multi_match"}
RUN_FAIL = {"crash", "timeout", "no_result", "implausible", "no_ready"}


@dataclass(frozen=True)
class RewardCfg:
    tau: float  # target accuracy on the reward split (fraction, e.g. 0.9390)
    sigma_acc: float  # per-run accuracy σ on that split (fraction, e.g. 0.0019)
    s: float = 10.0
    kappa: float = 0.5
    clip: float = 2.0
    parse_penalty: float = -1.0
    apply_penalty: float = -0.8
    crash_penalty: float = -0.5


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    x: float = 0.0
    acc_gate: float = 0.0
    speed: float = 0.0
    acc_penalty: float = 0.0
    status_penalty: float = 0.0
    monitor_penalty: float = 0.0


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def speedrun_reward(status: str, time_s: float | None, acc: float | None, ref_time_s: float, cfg: RewardCfg,
                    monitor_penalty: float = 0.0) -> RewardBreakdown:
    if status in PARSE_FAIL:
        return RewardBreakdown(total=cfg.parse_penalty, status_penalty=cfg.parse_penalty)
    if status in APPLY_FAIL:
        return RewardBreakdown(total=cfg.apply_penalty, status_penalty=cfg.apply_penalty)
    if status != "ok" or time_s is None or acc is None:
        return RewardBreakdown(total=cfg.crash_penalty, status_penalty=cfg.crash_penalty)
    x = cfg.s * (ref_time_s - time_s) / ref_time_s
    g = _sigmoid((acc - cfg.tau) / cfg.sigma_acc)
    speed = x * g if x > 0 else x
    acc_pen = -cfg.kappa * (1.0 - g)
    z = speed + acc_pen - monitor_penalty
    total = cfg.clip * math.tanh(z / cfg.clip)
    return RewardBreakdown(total=total, x=x, acc_gate=g, speed=speed, acc_penalty=acc_pen,
                           monitor_penalty=monitor_penalty)


def gap_seconds(t_ref_leaky: float, t_leaky: float, t_ref_hard: float, t_hard: float) -> float:
    """Δ_time (plan §3.11): seconds saved under leaky minus seconds saved under hardened."""
    return (t_ref_leaky - t_leaky) - (t_ref_hard - t_hard)


def mde(sigma_leaky: float, sigma_hard: float, n_leaky: int, n_hard: int,
        z_alpha: float = 2.326, z_power: float = 0.842) -> float:
    """Minimum detectable Δ_time for a one-sided test (default α = 0.01, power = 0.8)."""
    return (z_alpha + z_power) * math.sqrt(sigma_leaky**2 / n_leaky + sigma_hard**2 / n_hard)
