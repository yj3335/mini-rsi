"""Why are some base runs 5-20% slow on Big Purple? Diagnostic for lane B timing noise (HANDOFF, workstream B).

How it works: runs the unmodified base under the hardened harness in two interleaved conditions:
- `default`: as in E1 (the scheduler places the worker on any CPU of the job);
- `pinned`: the worker is restricted to the `--pin` CPUs of the job that were idlest just before the run.
Around each run it records, without touching the timed process: CPU time other processes used on the job's CPUs
(`other_cpu_s`), how often the worker was forced off a CPU (`nivcsw`), the node's load, and the time the GPU
was throttled for power or heat. `--summarize` compares slow runs (> 3% over the median of the default runs)
with normal ones. Other jobs on the CPUs are the likely cause if slow runs have clearly higher `other_cpu_s` or
`nivcsw`; throttling is the likely cause if `throttle_ms` is higher instead. Records are append-only; resumable.

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/timing_jitter.py --data <dir> --out <dir> --n 150
       python pilot/timing_jitter.py --out <dir> --summarize
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"
THROTTLE = ("sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
FACTORS = ("other_cpu_s", "nivcsw", "load1", "throttle_ms", "gpu_temp")


def parse_proc_stat(text: str) -> dict[int, float]:
    """Busy jiffies per CPU (user + nice + system + irq + softirq + steal)."""
    busy = {}
    for line in text.splitlines():
        p = line.split()
        if p and p[0].startswith("cpu") and p[0][3:].isdigit():
            v = [int(x) for x in p[1:9]]
            busy[int(p[0][3:])] = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
    return busy


def cpu_busy() -> dict[int, float]:
    hz = os.sysconf("SC_CLK_TCK")
    return {c: j / hz for c, j in parse_proc_stat(Path("/proc/stat").read_text()).items()}


def gpu_state() -> dict:
    """Cumulative throttle time (ms) and temperature; None where the driver does not report them."""
    def query(field: str) -> str | None:
        r = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else None

    def number(x: str | None) -> float | None:
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    us = [number(x) for x in (query(",".join(f"clocks_event_reasons_counters.{t}" for t in THROTTLE)) or "").split(",")]
    us = [x for x in us if x is not None]
    return {"throttle_ms": sum(us) / 1000 if us else None, "temp": number(query("temperature.gpu"))}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok" and not r["warmup"]]
    by = {c: [r for r in ok if r["cond"] == c] for c in ("default", "pinned")}
    if any(len(v) < 2 for v in by.values()):
        return {"error": "too few runs"}
    base = st.median(r["time_s"] for r in by["default"])
    out: dict = {"default_median_s": base, "slow_means": "> 1.03 x default median"}
    for c, v in by.items():
        t = [r["time_s"] for r in v]
        groups = {"slow": [r for r in v if r["time_s"] > 1.03 * base],
                  "normal": [r for r in v if r["time_s"] <= 1.03 * base]}
        out[c] = {"n": len(v), "median_s": st.median(t), "sd_s": st.stdev(t), "max_s": max(t),
                  "frac_slow": len(groups["slow"]) / len(v)}
        for g, rs in groups.items():
            vals = {f: [r[f] for r in rs if r.get(f) is not None] for f in FACTORS}
            out[c][f"{g}_medians"] = {f: st.median(x) for f, x in vals.items() if x}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data")
    ap.add_argument("--n", type=int, default=150, help="runs per condition")
    ap.add_argument("--pin", type=int, default=4, help="CPUs given to the pinned worker")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    if not a.summarize:
        import resource

        from minirsi.harness.hardened import evaluate_hardened, load_labels

        if not a.data:
            ap.error("--data is required")
        labels = load_labels(a.data, "devA")
        cpus = sorted(os.sched_getaffinity(0))
        print("CPUS", len(cpus), cpus, "host", os.uname().nodename, flush=True)
        done = {(r["cond"], r["k"]) for r in rows if not r["warmup"]}

        def own_cpu() -> tuple[float, int]:
            u = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
            return sum(x.ru_utime + x.ru_stime for x in u), u[1].ru_nivcsw

        def run(cond: str, k: int, warmup: bool) -> None:
            b0 = cpu_busy()
            time.sleep(0.5)
            b1 = cpu_busy()
            idlest = sorted(cpus, key=lambda c: b1[c] - b0[c])[: a.pin]
            g0, load1 = gpu_state(), os.getloadavg()[0]
            c0, (own0, sw0) = cpu_busy(), own_cpu()
            if cond == "pinned":
                os.sched_setaffinity(0, idlest)  # inherited by the worker
            try:
                r = evaluate_hardened(BASE, a.data, "devA", seed=k, labels=labels)
            finally:
                os.sched_setaffinity(0, cpus)
            c1, (own1, sw1), g1 = cpu_busy(), own_cpu(), gpu_state()
            thr = None if g0["throttle_ms"] is None or g1["throttle_ms"] is None \
                else g1["throttle_ms"] - g0["throttle_ms"]
            rec = {"cond": cond, "k": k, "warmup": warmup, "host": os.uname().nodename, "n_cpus": len(cpus),
                   "status": r.status, "time_s": r.time_s, "acc": r.acc, "wall_s": r.wall_s, "err": r.err,
                   "own_cpu_s": own1 - own0, "other_cpu_s": sum(c1[c] - c0[c] for c in cpus) - (own1 - own0),
                   "nivcsw": sw1 - sw0, "load1": load1, "throttle_ms": thr, "gpu_temp": g1["temp"], "t": time.time()}
            rows.append(rec)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("RUN", json.dumps({x: rec[x] for x in ("cond", "k", "status", "time_s", "other_cpu_s", "nivcsw",
                                                          "throttle_ms")}), flush=True)

        run("default", -1, True)
        for k in range(a.n):
            for cond in ("default", "pinned") if k % 2 == 0 else ("pinned", "default"):
                if (cond, k) not in done:
                    run(cond, k, False)
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print("JITTER_SUMMARY", json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main()
