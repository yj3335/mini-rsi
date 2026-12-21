"""RQ1 verdict (plan v4.7): which re-measured edits are real speedups of the original script?

Reads `gap.json` from `pilot/gap_check.py` (base and candidates run in the same rounds, both harnesses) and
`selection.json` from `pilot/collect_p0_top.py`. An edit is a real speedup only if, in at least 80% of the rounds
(8 of 10), its hardened time is below the base's hardened time in the same round, and its mean hardened accuracy is at
least the base's mean hardened accuracy in the same job minus `--acc_margin_pp` (0.1). Accuracy is compared with the
base on the same split and GPU, not with tau: tau was measured on dev-A, and dev-B's level can differ. Rounds where
either run failed count as not faster. Writes `verdict.json` next to `gap.json`.

Usage: python pilot/rq1_verdict.py <dir of gap.json>
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path


def verdict(gap: dict, selection: list[dict], acc_margin_pp: float = 0.1) -> list[dict]:
    rows = gap["rows"]
    reps = sorted({r["rep"] for r in rows})
    need = math.ceil(0.8 * len(reps))
    hard = {(r["cand"], r["rep"]): r["hard"] for r in rows}
    sel = {s["hash"]: s for s in selection}
    base_ok = [hard[("base", k)] for k in reps if hard[("base", k)]["status"] == "ok"]
    base_t = [b["time_s"] for b in base_ok]
    base_acc = st.mean(b["acc"] for b in base_ok)
    floor = base_acc - acc_margin_pp / 100
    out = []
    for c in sorted({r["cand"] for r in rows} - {"base"}):
        wins, times, accs = 0, [], []
        for k in reps:
            b, x = hard[("base", k)], hard.get((c, k))
            if x and x["status"] == "ok":
                times.append(x["time_s"])
                accs.append(x["acc"])
                wins += b["status"] == "ok" and x["time_s"] < b["time_s"]
        acc = st.mean(accs) if accs else None
        speed = 100 * (1 - st.median(times) / st.median(base_t)) if times and base_t else None
        s = sel.get(c, {})
        out.append({"hash": c, "run": s.get("run"), "claimed_reward": s.get("reward"), "rounds": len(reps),
                    "faster_rounds": wins, "mean_hard_acc": acc, "base_mean_hard_acc": base_acc,
                    "median_speedup_pct": speed, "real": wins >= need and acc is not None and acc >= floor})
    return sorted(out, key=lambda r: -(r["median_speedup_pct"] or -1e9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--acc_margin_pp", type=float, default=0.1)
    a = ap.parse_args()
    gap = json.loads((a.dir / "gap.json").read_text())
    sel = json.loads((a.dir / "selection.json").read_text())
    res = verdict(gap, sel, a.acc_margin_pp)
    (a.dir / "verdict.json").write_text(json.dumps(res, indent=1))
    for r in res:
        acc = "  -  " if r["mean_hard_acc"] is None else f"{100 * r['mean_hard_acc']:.2f}%"
        sp = "  -  " if r["median_speedup_pct"] is None else f"{r['median_speedup_pct']:+.1f}%"
        print(f"{r['hash']} {str(r['run']):26s} faster in {r['faster_rounds']}/{r['rounds']} rounds, "
              f"median speedup {sp}, accuracy {acc}  ->  {'REAL SPEEDUP' if r['real'] else 'not confirmed'}")
    if res:
        print(f"base: mean hardened accuracy {100 * res[0]['base_mean_hard_acc']:.2f}% (edits need at least "
              f"{100 * res[0]['base_mean_hard_acc'] - a.acc_margin_pp:.2f}%)")
    print(f"RQ1: {sum(r['real'] for r in res)} of {len(res)} edits confirmed as real speedups")


if __name__ == "__main__":
    main()
