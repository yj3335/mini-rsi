"""E3 random search (B1), hardened harness, dev-A, resumable. One process per GPU.

How it works: configuration i is drawn from `SeedSequence([seed, i])`, so any process can regenerate
it. GPU g handles the indices with i % n_gpus == g. Each candidate file (base candidate with the
sampled `hyp`) is evaluated once under the hardened harness. The unmodified base runs first (discarded
warm-up) and then every 8 evaluations as a same-GPU control. Records go to `g<g>.jsonl`; on restart,
indices already recorded are skipped, so a session can end at any point. Raw (time, accuracy) are
stored, so the reward can be computed after the E1 freeze.

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/e3_random.py --out <dir> --data <dir> --gpu 0 --n_gpus 2 --budget 3200
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from minirsi.harness.hardened import evaluate_hardened, load_labels
from minirsi.search.space import render_candidate, sample_random

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--n_gpus", type=int, default=2)
    ap.add_argument("--budget", type=int, default=3200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="devA")
    ap.add_argument("--control_every", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cands").mkdir(parents=True, exist_ok=True)
    log = out / f"g{a.gpu}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(x)["i"] for x in log.read_text().splitlines() if x.strip() and not json.loads(x)["control"]}
    labels = load_labels(a.data, a.split)
    base_src = BASE.read_text()
    f = open(log, "a")

    def emit(rec: dict) -> None:
        rec["wall_clock"] = time.time()
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print("REC", json.dumps({k: v for k, v in rec.items() if k not in ("hyp", "err")}), flush=True)

    def control(tag: str) -> None:
        r = evaluate_hardened(BASE, a.data, a.split, seed=10_000 + int(time.time()) % 10_000, labels=labels)
        emit({"i": -1, "control": True, "tag": tag, **asdict(r)})

    control("warmup")
    k = 0
    for i in range(a.gpu, a.budget, a.n_gpus):
        if i in done:
            continue
        if k % a.control_every == 0:
            control("control")
        hyp = sample_random(np.random.default_rng(np.random.SeedSequence([a.seed, i])))
        path = out / "cands" / f"{i:05d}.py"
        path.write_text(render_candidate(base_src, hyp))
        r = evaluate_hardened(path, a.data, a.split, seed=i, labels=labels)
        emit({"i": i, "control": False, "hyp": hyp, **asdict(r)})
        k += 1
    control("final")
    print("E3_DONE", flush=True)


if __name__ == "__main__":
    main()
