"""E1 preview (hardened side): run the refactored base candidate N times under the hardened MVP.

How it works: calls `minirsi.harness.hardened.evaluate_hardened` on `candidate.py` with seeds 0..N,
on dev-A. The parent's clock covers candidate import -> train -> predict -> logits on disk; accuracy is
computed by the parent. Run 0 is a discarded warm-up. Writes one JSON with all runs.

Usage: python pilot/e1_hardened.py --data <data dir> --n 50 --out e1pre_hardened_devA.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from minirsi.harness.hardened import evaluate_hardened, load_labels

CANDIDATE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split", default="devA")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labels = load_labels(a.data, a.split)
    rows = []
    for i in range(a.n + 1):
        r = asdict(evaluate_hardened(CANDIDATE, a.data, a.split, seed=i, labels=labels))
        r["i"] = i
        rows.append(r)
        print("RUN", json.dumps({k: v for k, v in r.items() if k != "err"}), flush=True)
        if r["status"] != "ok":
            print("ERR", r["err"][-400:], flush=True)
    Path(a.out).write_text(json.dumps({"split": a.split, "runs": rows}, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
