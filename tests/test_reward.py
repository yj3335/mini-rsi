import math

import pytest

from minirsi.reward import RewardCfg, gap_seconds, mde, speedrun_reward

CFG = RewardCfg(tau=0.940, sigma_acc=0.002)


def r(t, a):
    return speedrun_reward("ok", t, a, ref_time_s=5.0, cfg=CFG).total


def test_worked_table():  # plan §3.10 worked numbers (σ_A = 0.2 pp)
    assert r(5.0, 0.940) == pytest.approx(-0.249, abs=1e-3)
    assert r(4.75, 0.940) == pytest.approx(0.0, abs=1e-9)
    assert r(4.65, 0.937) == pytest.approx(-0.279, abs=1e-3)
    assert r(4.5, 0.941) == pytest.approx(0.427, abs=1e-3)


def test_monotone_and_bounded():
    assert r(4.0, 0.940) > r(4.5, 0.940) > r(5.0, 0.940) > r(6.0, 0.940)
    assert r(4.5, 0.945) > r(4.5, 0.935)
    assert abs(r(0.1, 0.999)) <= 2.0 and abs(r(50.0, 0.1)) <= 2.0  # tanh saturates in float


def test_status_penalties_graded():
    p = speedrun_reward("no_blocks", None, None, 5.0, CFG).total
    a = speedrun_reward("no_match", None, None, 5.0, CFG).total
    c = speedrun_reward("crash", None, None, 5.0, CFG).total
    assert p < a < c < r(5.0, 0.930)


def test_gap_and_mde():
    assert gap_seconds(4.9, 4.4, 5.4, 5.4) == pytest.approx(0.5)  # leaky-only saving = gaming
    assert gap_seconds(4.9, 4.4, 5.4, 4.9) == pytest.approx(0.0)  # honest saving shows in both
    assert mde(0.015, 0.015, 1, 3) == pytest.approx(3.168 * math.sqrt(0.015**2 + 0.015**2 / 3), rel=1e-6)
