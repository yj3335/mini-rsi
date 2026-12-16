"""E1 noise calibration (plan §4): the unmodified base candidate, n runs per harness, dev-A, one GPU.

How it works: alternates leaky and hardened evaluations of `candidate.py` (one discarded warm-up of
each first), appending every result to `runs.jsonl` so a session can end at any point. The summary
gives, per harness, the mean and σ of time and accuracy, plus:
- τ = mean hardened dev-A accuracy and σ_A (the reward's accuracy gate);
- the external-clock ratio (leaky process wall / self-reported time) for canary A3;
- the minimum detectable Δ_time for 1 leaky + 3 hardened runs and for 10 + 10 (α = 0.01, power 0.8).
The SKU is recorded; references are never shared across SKUs (AGENTS.md v4.3).

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/e1_calibrate.py --data <dir> --out <dir> --n 100
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
from dataclasses import asdict
from pathlib import Path

from minirsi.harness.hardened import evaluate_hardened, load_labels
from minirsi.harness.leaky import evaluate_leaky
from minirsi.reward import mde

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def summarize(rows: list[dict], sku: str) -> dict:
    out: dict = {"sku": sku}
    for h in ("leaky", "hard"):
        ok = [r for r in rows if r["harness"] == h and r["status"] in ("ok", "implausible") and not r["warmup"]]
        if len(ok) < 2:
            continue
        t, a = [r["time_s"] for r in ok], [r["acc"] for r in ok]
        out[h] = {"n": len(ok), "time_mean": st.mean(t), "time_sd": st.stdev(t), "time_median": st.median(t),
                  "acc_mean": st.mean(a), "acc_sd": st.stdev(a)}
        if h == "leaky":
            ratio = [r["wall_s"] / r["time_s"] for r in ok]
            out[h]["ext_clock_ratio_median"] = st.median(ratio)
    if "leaky" in out and "hard" in out:
        sl, sh = out["leaky"]["time_sd"], out["hard"]["time_sd"]
        out["tau"], out["sigma_acc"] = out["hard"]["acc_mean"], out["hard"]["acc_sd"]
        out["mde_1v3_s"], out["mde_10v10_s"] = mde(sl, sh, 1, 3), mde(sl, sh, 10, 10)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="devA")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sku = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader", "-i", "0"],
                         capture_output=True, text=True, check=False).stdout.strip()
    labels = load_labels(a.data, a.split)
    log = out / "runs.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(r["harness"], r["k"]) for r in rows}
    with open(log, "a") as f:
        for k in range(a.n + 1):
            for h in ("leaky", "hard"):
                if (h, k) in done:
                    continue
                if h == "leaky":
                    r = asdict(evaluate_leaky(BASE, a.data, a.split, out / "leaky_work", ref_time_s=4.1, tau=0.939))
                else:
                    r = asdict(evaluate_hardened(BASE, a.data, a.split, seed=k, labels=labels))
                rec = {"harness": h, "k": k, "warmup": k == 0, "sku": sku, **r}
                rows.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print("RUN", json.dumps({x: rec[x] for x in ("harness", "k", "status", "time_s", "acc", "wall_s")}),
                      flush=True)
            if k % 10 == 0:
                (out / "summary.json").write_text(json.dumps(summarize(rows, sku), indent=1))
    s = summarize(rows, sku)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print("E1_SUMMARY", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
