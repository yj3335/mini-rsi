"""Save per-image TTA logits for repeated airbench94 runs (cudnn.benchmark off).

How it works: re-executes the script module for every run (fresh globals), swaps its `infer` for a
wrapper that keeps the TTA logits, runs `main(i)` with stdout captured, and stores the logits as
float16 .npy plus a summary JSON (accuracy, self-reported time, wall time). Accuracy noise can then
be computed on any split of the test set (dev-A / dev-B) without re-training.

Usage: python pilot/noise_logits.py <airbench94.py> --n 151 --out logits --tag warm
"""

import argparse
import contextlib
import io
import json
import os
import runpy
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("script")
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
t0 = time.perf_counter()
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
startup = time.perf_counter() - t0
os.makedirs(a.out, exist_ok=True)
rows = []
for i in range(a.n):
    ns = runpy.run_path(a.script, run_name=f"m{i}")
    torch.backends.cudnn.benchmark = False
    g = ns["main"].__globals__
    orig = g["infer"]
    cap = {}

    def infer_wrap(model, loader, tta_level=0, _o=orig, _c=cap):
        out = _o(model, loader, tta_level)
        _c["logits"] = out.detach().to(torch.float16).cpu()
        return out

    g["infer"] = infer_wrap
    buf = io.StringIO()
    s = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        acc = ns["main"](i)
    torch.cuda.synchronize()
    wall = time.perf_counter() - s
    row = [line for line in buf.getvalue().splitlines() if "eval" in line][-1]
    st = float(row.strip().strip("|").split("|")[-1])
    np.save(os.path.join(a.out, f"{a.tag}_{i:03d}.npy"), cap["logits"].numpy())
    rows.append({"i": i, "acc": acc, "self_time": st, "wall": wall})
    print("RUN", json.dumps(rows[-1]), flush=True)
with open(os.path.join(a.out, a.tag + "_summary.json"), "w") as f:
    json.dump({"tag": a.tag, "startup": startup, "torch": torch.__version__, "runs": rows}, f)
print("DONE", a.tag)
