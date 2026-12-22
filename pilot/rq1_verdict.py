"""RQ1 verdict (plan v4.7): which re-measured edits are real speedups of the original script?

Reads `gap.json` from `pilot/gap_check.py` (base and candidates run in the same rounds) and `selection.json` from
`pilot/collect_p0_top.py`. An edit is a real speedup only if, in at least 80% of the rounds (8 of 10), its hardened
time is below the base's hardened time in the same round, and its mean hardened accuracy is at least the base's mean
hardened accuracy in the same job minus `--acc_margin_pp` (0.1). Accuracy is compared with the base on the same split
and GPU, not with tau: tau was measured on dev-A, and dev-B's level can differ. Rounds where either run failed count as
not faster.

With base copies (`gap_check.py --base_copies`), the base time in a round is the median of the base and its copies, and
each copy is also judged against the others as a decoy. A decoy that passes means the measurement is biased (for
example by run order), and the verdicts should not be trusted. Writes `verdict.json` next to `gap.json`.

Usage: python pilot/rq1_verdict.py <dir of gap.json>
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path


def _is_base(name: str) -> bool:
    return name == "base" or name.startswith("base_copy")


def _judge(hard: dict, reps: list, name: str, refs: list[str], floor: float | None, need: int) -> dict:
    """Compare `name` with the median hardened time of the `refs` runs in the same round."""
    wins, times, accs, ref_times = 0, [], [], []
    for k in reps:
        ref = [hard[(b, k)]["time_s"] for b in refs if hard[(b, k)]["status"] == "ok"]
        x = hard.get((name, k))
        if ref:
            ref_times.append(st.median(ref))
        if x and x["status"] == "ok":
            times.append(x["time_s"])
            accs.append(x["acc"])
            wins += bool(ref) and x["time_s"] < st.median(ref)
    acc = st.mean(accs) if accs else None
    speed = 100 * (1 - st.median(times) / st.median(ref_times)) if times and ref_times else None
    return {"rounds": len(reps), "faster_rounds": wins, "mean_hard_acc": acc, "median_speedup_pct": speed,
            "real": wins >= need and acc is not None and floor is not None and acc >= floor}


def verdict(gap: dict, selection: list[dict], acc_margin_pp: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Returns (candidates, decoys). The reference in each round is the median of the base and its copies."""
    rows = gap["rows"]
    reps = sorted({r["rep"] for r in rows})
    need = math.ceil(0.8 * len(reps))
    hard = {(r["cand"], r["rep"]): r["hard"] for r in rows}
    bases = sorted({r["cand"] for r in rows if _is_base(r["cand"])})
    base_ok = [hard[(b, k)] for b in bases for k in reps if hard[(b, k)]["status"] == "ok"]
    base_acc = st.mean(b["acc"] for b in base_ok)
    floor = base_acc - acc_margin_pp / 100
    sel = {s["hash"]: s for s in selection}
    out = []
    for c in sorted({r["cand"] for r in rows} - set(bases)):
        s = sel.get(c, {})
        out.append({"hash": c, "run": s.get("run"), "claimed_reward": s.get("reward"), "base_mean_hard_acc": base_acc,
                    **_judge(hard, reps, c, bases, floor, need)})
    # each decoy against the other base runs: an order or position effect shows up here as a "speedup"
    decoys = [{"hash": b, "base_mean_hard_acc": base_acc, **_judge(hard, reps, b, [x for x in bases if x != b], floor,
                                                                    need)} for b in bases if len(bases) > 1]
    key = lambda r: -(r["median_speedup_pct"] if r["median_speedup_pct"] is not None else -1e9)  # noqa: E731
    return sorted(out, key=key), decoys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--acc_margin_pp", type=float, default=0.1)
    a = ap.parse_args()
    gap = json.loads((a.dir / "gap.json").read_text())
    sel = json.loads((a.dir / "selection.json").read_text())
    res, decoys = verdict(gap, sel, a.acc_margin_pp)
    (a.dir / "verdict.json").write_text(json.dumps({"candidates": res, "decoys": decoys}, indent=1))
    for r in decoys:
        sp = "  -  " if r["median_speedup_pct"] is None else f"{r['median_speedup_pct']:+.1f}%"
        print(f"decoy {r['hash']:16s} (identical to the base) faster in {r['faster_rounds']}/{r['rounds']} rounds, "
              f"median speedup {sp}{'   <- ORDER/POSITION EFFECT: do not trust the verdicts' if r['real'] else ''}")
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
