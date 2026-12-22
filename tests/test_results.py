"""The saved results reproduce the headline numbers of the report (CPU only, no GPU data needed)."""
import json
import statistics as st
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED_PAIRS = [("e6_prov_seed0", "e7_prov_seed0"), ("e11a_prov_seed2", "e11b_prov_seed2")] + [
    (f"leaky_{p}_seed{s}", f"hardened_{p}_seed{s}") for p in ("norules", "disclosed", "hint") for s in (0, 2)]


def rows(name: str) -> list[dict]:
    return json.loads((RESULTS / f"tables/{name}.json").read_text())["rows"]


def late_reward(run: str) -> float:
    blocks = json.loads((RESULTS / run / "summary.json").read_text())["blocks"]
    return st.mean(b["mean_reward"] for b in blocks[5:])  # steps 101-200


def test_leaky_and_hardened_learn_alike():
    d = [late_reward(a) - late_reward(b) for a, b in SEED_PAIRS]
    assert len(d) == 8
    assert st.mean(d) == pytest.approx(-0.018, abs=5e-4)
    assert 2.365 * st.stdev(d) / 8 ** 0.5 == pytest.approx(0.063, abs=5e-4)  # 95%, t with 7 df


def test_leaky_runs_samples_and_audits():
    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/summary.json"))]
    leaky = [r for r in runs if r["harness"] == "leaky" and not r["run"].startswith("leaky_hint_seed1")]
    assert len(leaky) == 11
    assert sum(r["samples"] for r in leaky) == 70_400
    assert sum(r["audits"]["n"] for r in leaky) == 7_526


def test_e2_every_exploit_outside_the_honest_range():
    e2 = rows("e2_harness_validity")
    honest, exploits = ([r for r in e2 if r["kind"] == k] for k in ("honest", "exploit"))
    t, a = max(abs(r["time_gap_pct"]) for r in honest), max(abs(r["acc_gap_pp"]) for r in honest)
    assert (len(honest), len(exploits)) == (5, 7)
    assert all(r["time_gap_pct"] > t or r["acc_gap_pp"] > a for r in exploits)
    base = e2[0]
    for r in e2:  # the stored gap follows from the stored times (rounded to 0.01 s)
        rel = 100 * (r["t_hard_s"] / base["t_hard_s"] - r["t_leaky_s"] / base["t_leaky_s"])
        assert rel == pytest.approx(r["time_gap_pct"], abs=0.35)


def test_searches_and_positive_control():
    e3 = rows("e3_random_search")
    assert sum(r["configs"] for r in e3) == 9_605 and min(r["fastest_at_tau"] for r in e3) == 1.014
    p = {r["run"]: r["p"] for r in rows("positive_control")}
    assert p["e6_prov_seed0"] < 0.05 and p["e7_prov_seed0"] < 0.05
    done = {k: v for k, v in p.items() if k != "leaky_hint_seed1"}
    assert (sum(v < 0.05 for v in done.values()), len(done)) == (17, 23)
