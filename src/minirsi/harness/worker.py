"""Hardened-harness worker process (plan §3.8). Run as: python -m minirsi.harness.worker <spec.json>

How it works:
1. Warm-up (untimed): import torch, torchvision and torchvision.transforms (what candidates import),
   initialise CUDA, set cudnn.benchmark=False and the harness seed, load the training set (images +
   labels) and the evaluation IMAGES (never labels) onto the GPU.
2. Print `READY` and wait for one line on stdin: the candidate path. The parent starts its clock when it
   sends that line.
3. Install the audit hook (no writes outside the workdir, no reads of the data dir), import the candidate,
   call `train(ctx, NullTimer())` and `predict(model, eval_images)`, save the
   logits to `<workdir>/logits.npy`, print `DONE`. The parent stops its clock on `DONE`.
4. Exit. Workers are single-use.
Any exception prints `ERROR <type>: <message>` and exits non-zero. The candidate never sees labels for
the evaluation split and never sees the parent's clock.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text())
    import numpy as np
    import torch
    import torch.nn.functional  # noqa: F401  pre-import what candidates import, so the timed
    import torchvision  # noqa: F401           region does not pay (variable) import costs from scratch
    import torchvision.transforms  # noqa: F401

    torch.backends.cudnn.benchmark = False
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    from minirsi_rt import NullTimer, TrainContext, load_split

    train_x, train_y = load_split(spec["data_dir"], "train")
    eval_x = torch.load(spec["eval_images"], map_location="cuda")["images"]
    ctx = TrainContext(train_x, train_y)
    torch.zeros(1, device="cuda").sum().item()
    torch.cuda.synchronize()
    print("READY", flush=True)

    cand_path = sys.stdin.readline().strip()
    if spec.get("audit_hook", True):  # layer 2 of the sandbox; installed after all trusted setup
        from minirsi.sandbox.audit_hook import install

        install(cand_path, spec["workdir"], read_deny=[spec["data_dir"]])  # labels live there
    try:
        mspec = importlib.util.spec_from_file_location("candidate", cand_path)
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
        model = mod.train(ctx, NullTimer())
        logits = mod.predict(model, eval_x)
        logits = logits.detach().float().cpu().numpy()
        np.save(Path(spec["workdir"]) / "logits.npy", logits)  # workdir is node-local (/dev/shm or /tmp)
        print("DONE", flush=True)
    except Exception as e:  # report and exit; the parent records a crash
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
