"""Pure parts of pilot/timing_jitter.py (no GPU, no /proc)."""

import importlib.util
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "pilot/timing_jitter.py"
spec = importlib.util.spec_from_file_location("timing_jitter", P)
tj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tj)


def test_proc_stat_counts_busy_time_per_cpu():
    text = "cpu  9 9 9 9 9 9 9 9 0 0\ncpu0 10 1 2 500 7 3 4 5 0 0\ncpu12 1 0 0 9 0 0 0 0 0 0\nintr 5\n"
    assert tj.parse_proc_stat(text) == {0: 25, 12: 1}


def test_summary_separates_slow_runs_and_tolerates_missing_counters():
    def row(cond, t, other):
        return {"cond": cond, "warmup": False, "status": "ok", "time_s": t, "other_cpu_s": other, "nivcsw": 1,
                "load1": 2.0, "throttle_ms": None, "gpu_temp": 50.0}

    rows = [row("default", 4.6, 1.0)] * 9 + [row("default", 5.2, 30.0)] + [row("pinned", 4.6, 1.0)] * 10
    s = tj.summarize(rows)
    assert s["default"]["frac_slow"] == 0.1 and s["pinned"]["frac_slow"] == 0
    assert s["default"]["slow_medians"]["other_cpu_s"] == 30.0
    assert "throttle_ms" not in s["default"]["normal_medians"]
