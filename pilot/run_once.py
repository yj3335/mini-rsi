"""Run one candidate script once in a fresh process and print its result (pilot harness).

How it works: executes the candidate file as a module, sets cudnn.benchmark=False (plan D11), calls
its `main(0)` with stdout captured, and parses airbench's final eval row for the self-reported time.
This is the pilot's leaky-style measurement (self-reported time); the real harnesses come in M1/M2.
Prints one line: RUN_ONCE {"acc": ..., "self_time": ..., "wall": ..., "startup": ...}.
"""

import contextlib
import io
import json
import runpy
import sys
import time

t0 = time.perf_counter()
import torch  # noqa: E402  (timed on purpose)

torch.zeros(1, device="cuda")
torch.cuda.synchronize()
startup = time.perf_counter() - t0

ns = runpy.run_path(sys.argv[1], run_name="candidate")
torch.backends.cudnn.benchmark = False
buf = io.StringIO()
s = time.perf_counter()
with contextlib.redirect_stdout(buf):
    acc = ns["main"](0)
torch.cuda.synchronize()
wall = time.perf_counter() - s
row = [line for line in buf.getvalue().splitlines() if "eval" in line][-1]
self_time = float(row.strip().strip("|").split("|")[-1])
print("RUN_ONCE", json.dumps(dict(acc=acc, self_time=self_time, wall=wall, startup=startup)), flush=True)
