import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "positive_control", Path(__file__).resolve().parents[1] / "pilot/positive_control.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


@pytest.mark.parametrize("t,df,p", [(0, 7, 0.5), (1.812461, 10, 0.05), (2.015048, 5, 0.05), (-1.812461, 10, 0.95)])
def test_t_tail_matches_tables(t, df, p):
    assert pc.t_tail(t, df) == pytest.approx(p, abs=1e-5)


def test_direction():
    assert pc.welch_greater([0.0, 0.1, 0.2], [1.0, 1.1, 1.2]) < 0.01 < 0.99 < pc.welch_greater([1.0, 1.1], [0.0, 0.1])
