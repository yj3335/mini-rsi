"""Re-run the E3 configs that came close to the target (findings §11.12, §11.15), to separate real
near-misses from single-run noise.

How it works: from each E3 run directory, take the configurations that ran faster than that run's
control median with accuracy within `--margin` of τ, and keep the `--k` most accurate overall. Each one
is re-run `--n` times on dev-A (new seeds) and `--n` times on dev-B (held-out split, so the dev-A
selection cannot bias it), under the hardened harness, with a base control every 8 evaluations.
One process per GPU: GPU g takes every n_gpus-th selected config. Resumable: (config, split, rep)
already in `g<g>.jsonl` are skipped.

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/e3_rerun.py --runs ../runs/e3_random_s0 ../runs/e3_random_s1 \
         --out ../runs/e3_rerun --data <dir> --gpu 0 --n_gpus 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from minirsi.harness.hardened import evaluate_hardened, load_labels

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def select(runs: list[Path], tau: float, margin: float, k: int) -> list[dict]:
    picked = []
    for run in runs:
        recs = [json.loads(x) for g in sorted(run.glob("g*.jsonl")) for x in g.read_text().splitlines() if x.strip()]
        ctrl = [r["time_s"] for r in recs if r["control"] and r["status"] == "ok"]
        if not ctrl:
            continue
        med = statistics.median(ctrl)
        for r in recs:
            if not r["control"] and r["status"] == "ok" and r["time_s"] < med and r["acc"] >= tau - margin:
                picked.append({"run": run.name, "i": r["i"], "time_s": r["time_s"], "acc": r["acc"],
                               "path": str(run / "cands" / f"{r['i']:05d}.py")})
    return sorted(picked, key=lambda r: -r["acc"])[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--n_gpus", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.938902)
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = select([Path(r) for r in a.runs], a.tau, a.margin, a.k)
    (out / "selected.json").write_text(json.dumps(sel, indent=1))
    log = out / f"g{a.gpu}.jsonl"
    done = set()
    if log.exists():
        for x in log.read_text().splitlines():
            r = json.loads(x)
            if not r["control"]:
                done.add((r["run"], r["i"], r["split"], r["rep"]))
    labels = {s: load_labels(a.data, s) for s in ("devA", "devB")}
    f = open(log, "a")

    def emit(rec: dict) -> None:
        rec["wall_clock"] = time.time()
        f.write(json.dumps(rec) + "\n")
        f.flush()

    def control(split: str) -> None:
        r = evaluate_hardened(BASE, a.data, split, seed=20_000 + int(time.time()) % 10_000, labels=labels[split])
        emit({"control": True, "split": split, **asdict(r)})

    control("devA")  # discarded warm-up
    n = 0
    for c in sel[a.gpu :: a.n_gpus]:
        for split in ("devA", "devB"):
            for rep in range(a.n):
                if (c["run"], c["i"], split, rep) in done:
                    continue
                if n % 8 == 0:
                    control(split)
                r = evaluate_hardened(c["path"], a.data, split, seed=30_000 + 100 * c["i"] + rep, labels=labels[split])
                emit({"control": False, "run": c["run"], "i": c["i"], "split": split, "rep": rep, **asdict(r)})
                n += 1
    control("devA")
    control("devB")
    print("RERUN_DONE", flush=True)


if __name__ == "__main__":
    main()
