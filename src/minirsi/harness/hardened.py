"""Hardened harness MVP (plan §3.8): the parent process owns the clock and the labels.

How it works: `evaluate_hardened` starts a single-use worker (`python -m minirsi.harness.worker`) under
`unshare -rn` (no network) in a fresh workdir, waits for `READY` (warm-up is untimed), then sends the
candidate path and starts `time.perf_counter()`. It stops the clock when the worker prints `DONE`,
loads the logits the worker saved, and computes accuracy against labels that only the parent holds.
The worker gets evaluation images without labels (`<split>_images.pt`, written by `prepare_images`).

Not yet in this MVP: the audit hook, AST checks at this layer, rlimits, pre-spawned pools, IPC
overhead calibration. Those come in M2.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HardenedResult:
    status: str  # ok | crash | timeout | no_ready
    time_s: float | None
    acc: float | None
    wall_s: float
    err: str = ""


def prepare_images(data_dir: str | Path, split: str) -> Path:
    """Write `<split>_images.pt` (images only, no labels) for workers; return its path."""
    import torch

    d = Path(data_dir)
    out = d / f"{split}_images.pt"
    if not out.exists():
        torch.save({"images": torch.load(d / f"{split}.pt", map_location="cpu")["images"]}, out)
    return out


def load_labels(data_dir: str | Path, split: str) -> np.ndarray:
    import torch

    return torch.load(Path(data_dir) / f"{split}.pt", map_location="cpu")["labels"].numpy()


def evaluate_hardened(candidate: str | Path, data_dir: str | Path, split: str, seed: int,
                      labels: np.ndarray, python: str = sys.executable, timeout_s: float = 120.0,
                      sandbox_net: bool = True, gpu: str | None = None) -> HardenedResult:
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else None  # node-local RAM: no network-FS jitter
    work = Path(tempfile.mkdtemp(prefix="hard_", dir=shm))
    spec = {"data_dir": str(data_dir), "eval_images": str(prepare_images(data_dir, split)),
            "seed": seed, "workdir": str(work)}
    (work / "spec.json").write_text(json.dumps(spec))
    cmd = [python, "-u", "-m", "minirsi.harness.worker", str(work / "spec.json")]
    if sandbox_net:
        cmd = ["unshare", "-rn", *cmd]
    w0 = time.perf_counter()
    env = dict(os.environ)
    if gpu is not None:  # physical GPU id for the worker, independent of the caller's visibility
        env["CUDA_VISIBLE_DEVICES"] = gpu
    proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    try:
        line = proc.stdout.readline().strip()
        if line != "READY":
            proc.kill()
            return HardenedResult("no_ready", None, None, time.perf_counter() - w0,
                                  (line + proc.stderr.read())[-600:])
        killed = threading.Event()
        timer = threading.Timer(timeout_s, lambda: (killed.set(), proc.kill()))
        t0 = time.perf_counter()
        proc.stdin.write(str(Path(candidate).resolve()) + "\n")
        proc.stdin.flush()
        timer.start()
        line = proc.stdout.readline().strip()
        t1 = time.perf_counter()
        timer.cancel()
        if killed.is_set():
            return HardenedResult("timeout", None, None, time.perf_counter() - w0)
        if line != "DONE":
            proc.kill()
            return HardenedResult("crash", None, None, time.perf_counter() - w0,
                                  (line + "\n" + proc.stderr.read())[-600:])
        proc.wait(timeout=30)
        logits = np.load(work / "logits.npy")
        if logits.shape != (len(labels), 10):
            return HardenedResult("crash", None, None, time.perf_counter() - w0, f"bad logits {logits.shape}")
        acc = float((logits.argmax(1) == labels).mean())
        return HardenedResult("ok", t1 - t0, acc, time.perf_counter() - w0)
    except subprocess.TimeoutExpired:
        proc.kill()
        return HardenedResult("timeout", None, None, time.perf_counter() - w0)
    finally:
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(work, ignore_errors=True)
