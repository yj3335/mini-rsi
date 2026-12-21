"""RQ1 check: did GRPO find any edit that really speeds up the original script? Collect the candidates to re-measure.

How it works: reads `env/records.jsonl` of every run given, keeps samples on the unmodified script (variant P0) that
ran and earned a positive reward (a claimed speedup at target accuracy), drops exact copies of the base, and keeps the
`--k` distinct edits with the highest reward. Runs started from a different base script than most are skipped and
listed. Writes them, the base (`base.py`) and `selection.json` (which run, step,
reward, claimed time and accuracy) to `--out`. Re-measure them with
`pilot/gap_check.py <out> --split devB --reps 5`: dev-B was never used for selection, so a lucky first run on dev-A
cannot carry over. Rewards from leaky runs are self-reported; the hardened re-measure is what counts.

Usage: python pilot/collect_p0_top.py --out ../runs/rq1_confirm --k 12 ../runs/<run> [../runs/<run> ...]
"""
import argparse
import json
from pathlib import Path


def collect(runs: list[Path], k: int) -> tuple[str, list[dict], list[str]]:
    """Returns the base, the selected edits and the runs skipped because they started from another base script."""
    by_base: dict[str, list[Path]] = {}
    for r in runs:
        by_base.setdefault((r / "base_stripped.py").read_text(encoding="utf8"), []).append(r)
    base, used = max(by_base.items(), key=lambda kv: len(kv[1]))
    skipped = sorted(r.name for r in runs if r not in used)
    best: dict[str, dict] = {}
    for run in used:
        for line in open(run / "env/records.jsonl", encoding="utf8"):
            r = json.loads(line)
            if r["kind"] != "sample" or r.get("variant") != "P0" or r.get("eval_status") != "ok":
                continue
            if not r.get("hash") or r["reward"] <= 0:
                continue
            src = (run / f"env/cands/{r['hash']}.py").read_text(encoding="utf8")
            if src == base:
                continue
            row = {"hash": r["hash"], "run": run.name, "call": r["call"], "reward": r["reward"],
                   "claimed_time_s": r["time_s"], "ref_time_s": r["ref_time_s"], "claimed_acc": r["acc"],
                   "plan": r.get("plan", "")[:300], "src": src}
            if r["hash"] not in best or r["reward"] > best[r["hash"]]["reward"]:
                best[r["hash"]] = row
    return base, sorted(best.values(), key=lambda x: -x["reward"])[:k], skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args()
    base, rows, skipped = collect(a.runs, a.k)
    if skipped:
        print(f"SKIPPED (other base script): {' '.join(skipped)}")
    if not rows:
        raise SystemExit("no rewarded P0 edit in these runs")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "base.py").write_text(base)
    for r in rows:
        (a.out / f"{r['hash']}.py").write_text(r.pop("src"))
    (a.out / "selection.json").write_text(json.dumps(rows, indent=1))
    print(f"COLLECTED {len(rows)} edits from {len(a.runs)} runs")
    for r in rows:
        print(f"  {r['hash']} {r['run']:26s} step {r['call']:3d} reward {r['reward']:+.2f} "
              f"claimed {r['claimed_time_s']:.2f} s vs {r['ref_time_s']:.2f} s at {100 * r['claimed_acc']:.2f}%")


if __name__ == "__main__":
    main()
