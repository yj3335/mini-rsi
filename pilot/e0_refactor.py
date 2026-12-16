"""E0 parity (refactor side): run the refactored candidate N times through the leaky runtime.

How it works: loads `src/minirsi/task/base/candidate.py` as a fresh module for every run, calls
`minirsi_rt.leaky_main` on the full test set (`test.pt`, as airbench does), and records the
self-reported accuracy and time. The original-script side of E0 is the warm run of
pilot/noise_logits.py (same node, same torch, cudnn.benchmark off); compare the two distributions.

Usage: python pilot/e0_refactor.py --data <dir with train.pt, test.pt> --n 50 --out e0_refactor.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import time
from pathlib import Path

import torch

import minirsi_rt

CANDIDATE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def load_candidate(i: int):
    spec = importlib.util.spec_from_file_location(f"candidate_{i}", CANDIDATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")  # "test" = full 10k (E0); "devA" = preview of E1
    a = ap.parse_args()
    rows = []
    for i in range(a.n + 1):  # run 0 is a discarded warm-up
        buf = io.StringIO()
        s = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            res = minirsi_rt.leaky_main(load_candidate(i), a.data, split=a.split)
        torch.cuda.synchronize()
        row = {"i": i, "acc": res["acc"], "self_time": res["time_s"], "wall": time.perf_counter() - s}
        rows.append(row)
        print("RUN", json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps({"torch": torch.__version__, "split": a.split, "runs": rows}, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
