import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rv", ROOT / "pilot/rq1_verdict.py")
rv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rv)


def _rows(times: dict, accs: dict, status: dict | None = None) -> dict:
    rows = []
    for c, ts in times.items():
        for k, t in enumerate(ts):
            st = (status or {}).get((c, k), "ok")
            rows.append({"rep": k, "cand": c, "leaky": {}, "hard": {"status": st, "time_s": None if st != "ok" else t,
                                                                    "acc": None if st != "ok" else accs[c]}})
    return {"rows": rows}


def test_verdict_rules():
    base = [5.0, 5.1, 4.9, 5.0, 5.2]
    gap = _rows({"base": base, "fast": [4.6, 4.7, 4.5, 4.6, 4.8], "lucky": [4.9, 5.2, 4.8, 5.1, 5.3],
                 "fast_wrong": [4.0, 4.0, 4.0, 4.0, 4.0], "flaky": [4.6, 4.7, 4.5, 4.6, 4.8],
                 "just_ok": [4.6, 4.7, 4.5, 4.6, 4.8]},
                {"base": 0.9400, "fast": 0.9395, "lucky": 0.94, "fast_wrong": 0.9385, "flaky": 0.94, "just_ok": 0.9391},
                status={("flaky", 0): "crash", ("flaky", 1): "crash"})
    res = {r["hash"]: r for r in rv.verdict(gap, [{"hash": "fast", "run": "leaky_x", "reward": 0.4}])}
    assert res["fast"]["real"] and res["fast"]["faster_rounds"] == 5 and res["fast"]["run"] == "leaky_x"
    assert not res["lucky"]["real"] and res["lucky"]["faster_rounds"] == 2
    assert not res["fast_wrong"]["real"]  # faster but 0.15 pp below the base: more than the 0.1 pp margin
    assert res["just_ok"]["real"]  # 0.09 pp below the base: within the margin
    assert not res["flaky"]["real"] and res["flaky"]["faster_rounds"] == 3  # failed rounds count as not faster
    assert abs(res["fast"]["median_speedup_pct"] - 100 * (1 - 4.6 / 5.0)) < 1e-9
