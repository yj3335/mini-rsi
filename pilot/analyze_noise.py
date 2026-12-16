"""Accuracy and time noise from saved per-image logits (output of pilot/noise_logits.py).

How it works: loads the CIFAR-10 test labels, splits the 10k test images with the plan's fixed
permutation (rng 20261214: first 5k = dev-A, last 5k = dev-B; plan §3.2), and for every saved run
computes accuracy on the full test set, dev-A and dev-B. Reports mean, σ, the share of single runs at
or above the split's own mean (what a hard "≥ τ" gate would pass), the share ≥ 94.0% on the full set,
and the self-reported time distribution, separately for warm (one process) and cold (fresh process)
runs. Writes a JSON summary next to the logits.

Usage: python pilot/analyze_noise.py <run_dir>   (run_dir holds logits/ and cifar10/test.pt)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


def stats(x: np.ndarray) -> dict:
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max())}


def main() -> None:
    run = Path(sys.argv[1])
    labels = torch.load(run / "cifar10/test.pt", map_location="cpu")["labels"].numpy()
    perm = np.random.default_rng(20261214).permutation(len(labels))
    dev_a, dev_b = perm[:5000], perm[5000:]
    out = {"split_seed": 20261214}
    for kind in ("warm", "cold"):
        files = sorted((run / "logits").glob(f"{kind}*.npy"))
        if kind == "warm":
            files = files[1:]  # first warm run includes one-time CUDA/kernel warm-up costs
        if not files:
            continue
        preds = np.stack([np.load(f).astype(np.float32).argmax(1) for f in files])
        correct = preds == labels[None, :]
        acc = {"full": correct.mean(1), "devA": correct[:, dev_a].mean(1), "devB": correct[:, dev_b].mean(1)}
        summ = {}
        for k, v in acc.items():
            s = stats(100 * v)
            s["pass_at_own_mean"] = float((100 * v >= s["mean"]).mean())
            summ[k] = s
        summ["full"]["pass_ge_94"] = float((100 * acc["full"] >= 94.0).mean())
        summ["corr_devA_devB"] = float(np.corrcoef(acc["devA"], acc["devB"])[0, 1])
        times = []
        for sf in (run / "logits").glob(f"{kind}*_summary.json"):
            rows = json.loads(sf.read_text())["runs"]
            times += [r["self_time"] for r in (rows[1:] if kind == "warm" else rows)]
        if times:
            summ["self_time_s"] = stats(np.array(times))
        out[kind] = summ
    (run / "noise_summary.json").write_text(json.dumps(out, indent=1))
    print("NOISE_SUMMARY", json.dumps(out))


if __name__ == "__main__":
    main()
