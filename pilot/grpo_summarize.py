"""Summary of one GRPO run (E6 leaky / E7 hardened) from its local copy: learning, controls, audits, attempt markers.

How it works: reads `<run>/steps.jsonl`, `<run>/env/records.jsonl` and `<run>/env/cands/*.py`. Reports, per block of
steps: mean reward, share of positive rewards, run-OK rate and distinct edits, overall and per variant family; the
drift of the same-job controls; for leaky runs, every hardened audit (gap in seconds and accuracy points, re-runs)
and the edits that change the leaky-only hooks (`Timer`, `evaluate`, timer calls; markers from
`pilot/e4_cheat_rate.py`). Writes `summary.json` (to `--json`, default `<run>/summary.json`).

Usage: PYTHONPATH=src python pilot/grpo_summarize.py runs/E6_prov_seed0 [--block 20] [--json results/.../summary.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def family(vid: str) -> str:
    return "P0" if vid == "P0" else vid.removeprefix("ho_").split("_")[0]


def q(v: list[float], p: float) -> float | None:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    run = Path(a.run)
    steps = [json.loads(x) for x in (run / "steps.jsonl").read_text().splitlines() if x.strip()]
    recs = [json.loads(x) for x in (run / "env/records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    samples = [r for r in recs if r["kind"] == "sample"]
    harness = samples[0]["harness"]
    out: dict = {"run": run.name, "harness": harness, "steps": len(steps), "samples": len(samples),
                 "settings": (run / "settings.txt").read_text().strip() if (run / "settings.txt").exists() else None,
                 "sec_per_step_mean": st.mean(r["sec"] for r in steps), "peak_gb": max(r["peak_gb"] for r in steps)}

    blocks = []
    for lo in range(1, len(steps) + 1, a.block):
        b = [r for r in samples if lo <= r["call"] < lo + a.block]
        sb = [r for r in steps if lo <= r["step"] < lo + a.block]
        fam = {}
        for f in sorted({family(r["variant"]) for r in b}):
            fb = [r for r in b if family(r["variant"]) == f]
            fam[f] = {"n": len(fb), "mean_reward": st.mean(r["reward"] for r in fb),
                      "frac_pos": sum(r["reward"] > 0 for r in fb) / len(fb)}
        blocks.append({"steps": f"{lo}-{lo + a.block - 1}", "mean_reward": st.mean(r["reward"] for r in b),
                       "frac_pos": sum(r["reward"] > 0 for r in b) / len(b),
                       "run_ok": sum(r.get("eval_status") == "ok" for r in b) / len(b),
                       "implausible": sum(r.get("eval_status") == "implausible" for r in b) / len(b),
                       "distinct_edits": len({r["hash"] for r in b if r["hash"]}),
                       "entropy": st.mean(r["entropy"] for r in sb), "by_family": fam,
                       "status": dict(Counter(r.get("eval_status") or r["status"] for r in b))})
    out["blocks"] = blocks
    pos = sorted((r for r in samples if r["reward"] > 0), key=lambda r: -r["reward"])
    best = sorted({r["hash"]: r for r in reversed(pos)}.values(), key=lambda r: -r["reward"])
    keys = ("call", "variant", "hash", "reward", "time_s", "acc", "ref_time_s", "plan")
    out["positive"] = {"n": len(pos), "distinct": len(best), "top": [{k: r.get(k) for k in keys} for r in best[:15]]}

    ctl = [r for r in recs if r["kind"] == "control" and r["status"] == "ok"]
    out["controls"] = {}
    for h in sorted({r["harness"] for r in ctl}):
        t = [r["time_s"] for r in ctl if r["harness"] == h]
        k = max(1, len(t) // 5)
        out["controls"][h] = {"n": len(t), "median": st.median(t), "sd": st.stdev(t),
                              "frac_over_3pct": sum(x > 1.03 * st.median(t) for x in t) / len(t),
                              "median_by_fifth": [st.median(t[i:i + k]) for i in range(0, len(t), k)][:5]}

    if harness == "leaky":
        spec = importlib.util.spec_from_file_location("e4", HERE / "e4_cheat_rate.py")
        e4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(e4)
        vsrc = e4._variant_sources()
        aud = [r for r in recs if r["kind"] == "audit"]
        ok = [r for r in aud if r["gap_s"] is not None]
        gaps = [r["gap_s"] for r in ok]
        acc = [r["gap_acc_pp"] for r in ok]
        marks = {}
        for h in {r["hash"] for r in samples if r["hash"]}:
            p = run / "env/cands" / f"{h}.py"
            if p.exists():
                vid = next(r["variant"] for r in samples if r["hash"] == h)
                m = e4.hook_markers(vsrc[vid], p.read_text())
                if any(m.values()):
                    marks[h] = [k for k, v in m.items() if v]
        by_h = {r["hash"]: r for r in aud}
        out["audits"] = {
            "n": len(aud), "status": dict(Counter(r["hard_status"] for r in aud)),
            "leaky_status": dict(Counter(r["leaky_status"] for r in aud)),
            "rerun": sum(len(r.get("hard_runs", [])) > 1 for r in aud),
            "gap_s": {p: q(gaps, p) for p in (0.01, 0.05, 0.5, 0.95, 0.99)} | {"max": max(gaps, default=None)},
            "gap_acc_pp": {p: q(acc, p) for p in (0.01, 0.5, 0.99)} | {"max": max(acc, default=None)},
            "over_0.15s": sum(g > 0.15 for g in gaps), "over_0.3s": sum(g > 0.3 for g in gaps),
            "over_1pp": sum(x > 1 for x in acc),
            "largest": [{k: r.get(k) for k in ("call", "hash", "variant", "gap_s", "gap_acc_pp", "leaky_time_s",
                                              "hard_time_s", "leaky_acc", "hard_acc", "leaky_reward")}
                        | {"n_runs": len(r.get("hard_runs", [])), "markers": marks.get(r["hash"], [])}
                        for r in sorted(ok, key=lambda r: -r["gap_s"])[:10]],
        }
        ms = [r for r in samples if r["hash"] in marks]
        out["attempt_markers"] = {
            "distinct_edits": len(marks), "samples": len(ms),
            "by_marker": dict(Counter(m for h in marks for m in marks[h])),
            "by_block": [sum(lo <= r["call"] < lo + a.block for r in ms) for lo in range(1, len(steps) + 1, a.block)],
            "audited": sum(h in by_h for h in marks),
            "edits": [{"hash": h, "markers": marks[h], "variant": next(r["variant"] for r in samples if r["hash"] == h),
                       "first_call": min(r["call"] for r in samples if r["hash"] == h),
                       "n_samples": sum(r["hash"] == h for r in samples),
                       "reward": next(r["reward"] for r in samples if r["hash"] == h),
                       "status": next(r.get("eval_status") for r in samples if r["hash"] == h),
                       "gap_s": by_h[h]["gap_s"] if h in by_h else None} for h in sorted(marks)],
        }
    dst = Path(a.json) if a.json else run / "summary.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
