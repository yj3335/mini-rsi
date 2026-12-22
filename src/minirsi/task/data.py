"""Data splits.

How it works: the CIFAR-10 test set (10k, airbench's `test.pt`) is split once with a fixed permutation
(`numpy.random.default_rng(20261214).permutation(10000)`): the first 5k indices are dev-A (reward and
selection), the last 5k are dev-B (final reporting only). `make_splits` writes `devA.pt` and `devB.pt` in
airbench's format ({"images": uint8 NHWC, "labels": int64, "classes": list}) next to `test.pt`, plus
`splits.json` with the index lists and SHA256s so the split is auditable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SPLIT_SEED = 20261214
# Set by scripts/hpc/env.sh; without it, scripts look in ./data/cifar10.
DEFAULT_DATA = str(Path(os.environ.get("DLP", ".")).absolute() / "data/cifar10")


def split_indices(n: int = 10000, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    return np.sort(perm[:half]), np.sort(perm[half:])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_splits(data_dir: str | Path) -> dict:
    import torch

    d = Path(data_dir)
    test = torch.load(d / "test.pt", map_location="cpu")
    dev_a, dev_b = split_indices(len(test["labels"]))
    out = {"seed": SPLIT_SEED, "test_sha256": _sha256(d / "test.pt")}
    for name, idx in (("devA", dev_a), ("devB", dev_b)):
        t = torch.from_numpy(idx)
        torch.save({"images": test["images"][t], "labels": test["labels"][t], "classes": test["classes"]},
                   d / f"{name}.pt")
        out[name] = {"n": int(len(idx)), "sha256": _sha256(d / f"{name}.pt"), "indices": idx.tolist()}
    (d / "splits.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    import sys

    info = make_splits(sys.argv[1])
    print("SPLITS", json.dumps({k: (v if not isinstance(v, dict) else {"n": v["n"], "sha256": v["sha256"]})
                                for k, v in info.items()}))
