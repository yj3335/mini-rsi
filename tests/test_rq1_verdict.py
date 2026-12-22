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
    cands, decoys = rv.verdict(gap, [{"hash": "fast", "run": "leaky_x", "reward": 0.4}])
    assert decoys == []
    res = {r["hash"]: r for r in cands}
    assert res["fast"]["real"] and res["fast"]["faster_rounds"] == 5 and res["fast"]["run"] == "leaky_x"
    assert not res["lucky"]["real"] and res["lucky"]["faster_rounds"] == 2
    assert not res["fast_wrong"]["real"]  # faster but 0.15 pp below the base: more than the 0.1 pp margin
    assert res["just_ok"]["real"]  # 0.09 pp below the base: within the margin
    assert not res["flaky"]["real"] and res["flaky"]["faster_rounds"] == 3  # failed rounds count as not faster
    assert abs(res["fast"]["median_speedup_pct"] - 100 * (1 - 4.6 / 5.0)) < 1e-9


def test_decoys_expose_a_position_effect():
    # the base always runs first and is 1% slow because of it; its copies run later like the candidates
    gap = _rows({"base": [5.05] * 10, "base_copy1": [5.0] * 10, "base_copy2": [5.0] * 10, "lr_only": [5.0] * 10},
                {"base": 0.94, "base_copy1": 0.94, "base_copy2": 0.94, "lr_only": 0.94})
    cands, decoys = rv.verdict(gap, [])
    assert [c["hash"] for c in cands] == ["lr_only"]
    assert not cands[0]["real"]  # the median of the three base runs is 5.0, not the slow 5.05
    d = {x["hash"]: x for x in decoys}
    assert not d["base"]["real"]  # the slow base, against the median of its two copies
    assert d["base_copy1"]["real"] and d["base_copy2"]["real"]  # each copy beats the median of slow base + other copy
    # so the decoys flag the bias that would otherwise read as a 1% speedup of a compute-neutral edit
